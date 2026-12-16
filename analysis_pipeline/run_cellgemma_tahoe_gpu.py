#!/usr/bin/env python3
"""
Standalone Official End-to-End CellGemma (Gemma 4 E4B) + Tahoe-100M ExpressionDecoder Test on HeLa -> >1,000x HSR.
Run inside a lightweight venv inheriting PyTorch from scrna with transformers>=5.0 so scrna's geneformer stays intact:
  ./anaconda3/envs/scrna/bin/python3 -m venv --system-site-packages ./cg5_env
  ./cg5_env/bin/pip install -q -U "transformers>=5.0" "huggingface-hub>=1.0" accelerate
  ./cg5_env/bin/python3 ./run_cellgemma_tahoe_gpu.py
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

import numpy as np
import pandas as pd

try:
    import prep
except Exception:
    pass
_orig_sd = pd.StringDtype.__init__
def _compat_sd(self, storage=None, *a, **kw):
    return _orig_sd(self, storage=storage)
pd.StringDtype.__init__ = _compat_sd
try:
    from pandas.core.arrays.string_ import StringDtype as _SDC
    _SDC.__init__ = _compat_sd
except Exception:
    pass

import torch
from torch import nn
import safetensors.torch
from huggingface_hub import hf_hub_download
from scipy import stats
import scanpy as sc
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

T0 = time.time()
MODEL_ID = "google/cellgemma-e4b"
P_CORPUS = "./bogo_standardized_corpus/BOGO_FullORFeome_Standardized_Corpus_v1.pkl"
P_SCRNA  = "./external_data/sc_temp/DMSO_v3/outs/filtered_feature_bc_matrix.h5"

print("=" * 94)
print(f"OFFICIAL END-TO-END CELLGEMMA-E4B + TAHOE-100M DECODER ON HELA -> >1,000x HSR (transformers={transformers.__version__})")
print("=" * 94)

assert torch.cuda.is_available(), "CUDA GPU not visible!"
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"  GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")

C = pd.read_pickle(P_CORPUS).reset_index(drop=True)
in_h = (C["in_independent_HSR_test"].values == 1)
hsr_syms = C["Gene_Symbol"].astype(str).str.upper().values[in_h]
is_sil_h = (C["is_native_silent_10x0"].values[in_h] == 1)
CH_hsr = {"Doxorubicin": 0.749, "TFT": 0.935, "Cisplatin": 0.943}
Y_hsr_bio = {k: C[f"test_HSR_bio_{k}"].values[in_h] for k in CH_hsr}

class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))
    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps

t_cfg = json.load(open(hf_hub_download(MODEL_ID, "decoders/tahoe/config.json"), encoding="utf-8"))
tahoe_dec = ExpressionDecoder(t_cfg["input_dim"], t_cfg["hidden_dims"])
tahoe_dec.load_state_dict(safetensors.torch.load_file(hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors")))
tahoe_dec.eval()
tahoe_mean_d = {k.upper(): float(v) for k, v in json.load(open(hf_hub_download(MODEL_ID, "decoders/tahoe/mean_delta_global.json"), encoding="utf-8")).items()}
ctrl_sample = json.load(open(hf_hub_download(MODEL_ID, "controls_sample.json"), encoding="utf-8"))
tahoe_genes = [g.upper() for g in ctrl_sample["tahoe"]["genes"] if g.upper() in tahoe_mean_d]

ad_h = sc.read_10x_h5(P_SCRNA); ad_h.var_names_make_unique()
hela_map = pd.Series(np.asarray(ad_h.X.sum(0)).ravel(), index=[str(g).upper() for g in ad_h.var_names]).groupby(level=0).sum()
raw_vec = np.array([float(hela_map.get(g, 0.0)) for g in tahoe_genes], np.float32)
hela_ctrl = np.log1p(raw_vec / max(raw_vec.sum(), 1.0) * 1543.0)
mean_vec  = np.array([tahoe_mean_d[g] for g in tahoe_genes], np.float32)
hela_base = np.maximum(0.0, hela_ctrl + mean_vec)

def src_sent(vec):
    rk = [tahoe_genes[i] for i in np.argsort(vec)[::-1] if vec[i] > 0]
    return " ".join(rk[:1000])

PROMPT_INST = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)
DRUG_SPECS = {
    "Doxorubicin": ("Doxorubicin", "COc1cccc2C(=O)c3c(O)c4C[C@](O)(C(=O)CO)C[C@H](O[C@H]5C[C@H](N)[C@H](O)[C@H](C)O5)c4c(O)c3C(=O)c12", 0.005),
    "TFT":         ("Trifluridine", "O=c1[nH]c(=O)n([C@H]2C[C@H](O)[C@@H](CO)O2)cc1C(F)(F)F", 0.75),
    "Cisplatin":   ("Cisplatin", "[NH3][Pt]([NH3])(Cl)Cl", 0.333),
}

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", torch_dtype=torch.bfloat16).eval()

eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
eos_ids = sorted(set(eid for eid in (tokenizer.eos_token_id, eot_id) if isinstance(eid, int) and eid >= 0))
pad_id = tokenizer.pad_token_id if isinstance(tokenizer.pad_token_id, int) else eos_ids[0]
g2idx = {g: i for i, g in enumerate(tahoe_genes)}
TASK_OH = [0.0]*7 + [1.0]

for dr, (dname, smi, conc) in DRUG_SPECS.items():
    p_txt = f"Drug name: {dname}\nDrug SMILES: {smi}\nConcentration: {conc} uM"
    prompt = f"{PROMPT_INST}\n\n{p_txt}\n\nSource: {src_sent(hela_ctrl)}\n\nMean Global prediction: {src_sent(hela_base)}\nTarget: "
    inp = tokenizer(f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n", return_tensors="pt", add_special_tokens=False).to(model.device)
    lfc_reps = []
    sample_toks = []
    for rep_i in range(5):
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=2048, do_sample=True, temperature=0.7,
                                 pad_token_id=pad_id, eos_token_id=eos_ids)
        resp = tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        toks = resp.split()
        if rep_i == 0:
            sample_toks = toks[:10]
        up = [t[1:].upper() for t in toks if t.startswith("+") and t[1:].upper() in g2idx]
        dn = [t[1:].upper() for t in toks if t.startswith("-") and t[1:].upper() in g2idx]
        rvec = np.zeros_like(hela_base)
        if up or dn:
            feats, cvals, idxs = [], [], []
            for is_u, gl in ((1.0, up), (0.0, dn)):
                for rk, g in enumerate(gl):
                    ix = g2idx[g]
                    feats.append([is_u, float(rk), float(len(up)), float(len(dn))] + TASK_OH)
                    cvals.append(hela_base[ix]); idxs.append(ix)
            with torch.no_grad():
                dlt = tahoe_dec(torch.tensor(feats, dtype=torch.float32), torch.tensor(cvals, dtype=torch.float32))
            rvec[idxs] = dlt.cpu().numpy().flatten()
        lfc_reps.append((hela_base + rvec) - hela_ctrl)

    lfc_mean = np.mean(lfc_reps, axis=0)
    s_lfc = pd.Series(lfc_mean, index=tahoe_genes)
    pred_hsr = np.array([s_lfc.get(g, np.nan) for g in hsr_syms], float)
    ok = np.isfinite(pred_hsr) & np.isfinite(Y_hsr_bio[dr])
    ok_e = ok & (~is_sil_h)
    ok_s = ok & is_sil_h
    r_all = stats.pearsonr(pred_hsr[ok], Y_hsr_bio[dr][ok]).statistic
    r_exp = stats.pearsonr(pred_hsr[ok_e], Y_hsr_bio[dr][ok_e]).statistic if np.std(pred_hsr[ok_e]) > 1e-9 else 0.0
    r_sil = stats.pearsonr(pred_hsr[ok_s], Y_hsr_bio[dr][ok_s]).statistic if np.std(pred_hsr[ok_s]) > 1e-9 else 0.0
    n_res_sil = int((np.abs(pred_hsr[ok_s] - np.array([tahoe_mean_d.get(g, 0.0) for g in hsr_syms[ok_s]])) > 1e-5).sum())
    print(f"\n  [{dr:11s}] Top generated tokens: {' '.join(sample_toks)}")
    print(f"    Predicted drug-LFC vs >1,000x GOF BioHSR (n={int(ok.sum())}): "
          f"All={100*r_all/CH_hsr[dr]:+5.1f}% (r={r_all:+.3f}) | "
          f"Expr={100*r_exp/CH_hsr[dr]:+5.1f}% | Silent={100*r_sil/CH_hsr[dr]:+5.1f}% (silent genes with non-zero residual={n_res_sil}/{int(ok_s.sum())})")

print(f"\n[DONE IN {time.time() - T0:.1f}s]")
