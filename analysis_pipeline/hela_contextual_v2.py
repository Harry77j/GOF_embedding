#!/usr/bin/env python3
"""
hela_contextual.py -- HeLa-contextualised Geneformer gene embeddings from the
                      repaired v3 Cell Ranger run, for the Claim 2 control.

Why: our Geneformer numbers so far come from the STATIC token embedding table.
The fair objection is that Geneformer is a contextual model and we never gave it
a cell. This runs the real thing: tokenise the HeLa cells, forward pass, and take
each gene's hidden state averaged over cells (Geneformer's own emb_mode="gene").

Two limits to report with the result, because they bound what it can show:

  1. COVERAGE BIAS. Geneformer only contextualises genes present in a cell's
     expressed-gene list. ORFs not expressed in HeLa get no embedding at all,
     so the test runs on a biased subset of the library. Report the overlap.

  2. THIS TESTS THE AXIS WE ALREADY KNOW IS UNINFORMATIVE. A HeLa-contextualised
     embedding describes the gene's ENDOGENOUS state. Endogenous HeLa expression
     does not predict the overexpression effect (rho +0.016, p = 0.061), and
     adding it to the model moved performance 0.3129 -> 0.3127. So we predict,
     before running it, that contextualised embeddings land in the same 3-10%
     band as the static ones. If they jump above ~15%, that prediction is wrong
     and contextualisation matters after all.

Usage (on the GPU box, with the Geneformer repo installed):
    python3 hela_contextual.py /path/to/DMSO_v3/outs/filtered_feature_bc_matrix \
        --model /path/to/Geneformer-V2-316M --out hela_ctx_emb.npz
Add --all-samples with a parent directory to pool all five conditions.
"""
import os, pickle, argparse
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import torch
from datasets import load_from_disk
from transformers import BertForMaskedLM
import geneformer
from geneformer import TranscriptomeTokenizer
from geneformer.tokenizer import TOKEN_DICTIONARY_FILE

ap = argparse.ArgumentParser()
ap.add_argument("matrix", help="filtered_feature_bc_matrix dir (or parent with --all-samples)")
ap.add_argument("--model", required=True, help="Geneformer model dir (V2-316M)")
ap.add_argument("--dict", default=None, help="token_dictionary pkl; default = Geneformer V2")
ap.add_argument("--genes", default="bogo_genes.txt")
ap.add_argument("--out", default="hela_ctx_emb.npz")
ap.add_argument("--all-samples", action="store_true")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--emb-layer", type=int, default=-1, help="-1 = penultimate layer (Geneformer default)")
ap.add_argument("--retokenize", action="store_true")
a = ap.parse_args()

# ------------------------------------------------------------------ 1 & 2. load / tokenise (reuse if ready)
tok_dir = "hela_tok.dataset"
if os.path.isdir(tok_dir) and not a.retokenize and not a.all_samples:
    ds = load_from_disk(tok_dir)
    n_cells = len(ds)
    print(f"reusing existing {tok_dir} ({n_cells} cells)")
else:
    def load_one(d, tag):
        x = sc.read_10x_mtx(d, var_names="gene_ids", make_unique=True)
        x.obs["sample"] = tag
        return x

    if a.all_samples:
        parts = []
        for s in sorted(os.listdir(a.matrix)):
            p = os.path.join(a.matrix, s, "outs", "filtered_feature_bc_matrix")
            if os.path.isdir(p):
                parts.append(load_one(p, s))
                print(f"  loaded {s}: {parts[-1].shape}")
        adata = ad.concat(parts, label=None)
    else:
        adata = load_one(a.matrix, "DMSO")
    print(f"cells x genes: {adata.shape}")

    tg = [v for v in adata.var_names if str(v).startswith("BOGO_")]
    if tg:
        adata = adata[:, [v for v in adata.var_names if v not in tg]].copy()
        print(f"dropped {len(tg)} transgene features")

    adata.var["ensembl_id"] = [str(v).split(".")[0] for v in adata.var_names]
    adata.obs["n_counts"] = np.asarray(adata.X.sum(1)).ravel()
    adata = adata[adata.obs.n_counts > 0].copy()
    print(f"after filtering: {adata.shape}, median counts {np.median(adata.obs.n_counts):.0f}")

    os.makedirs("_tok_in", exist_ok=True)
    for old in os.listdir("_tok_in"):
        os.remove(os.path.join("_tok_in", old))
    adata.write(os.path.join("_tok_in", "_hela_for_geneformer.h5ad"))

    tk_args = {"token_dictionary_file": a.dict} if a.dict else {}
    tk = TranscriptomeTokenizer({"sample": "sample"}, nproc=8, **tk_args)
    tk.tokenize_data("_tok_in", ".", "hela_tok", file_format="h5ad")
    ds = load_from_disk(tok_dir)
    n_cells = len(ds)
    print(f"tokenised -> {tok_dir} ({n_cells} cells)")

# ------------------------------------------------------------------ 3. streaming GPU extract (constant VRAM)
dict_path = a.dict if a.dict else str(TOKEN_DICTIONARY_FILE)
with open(dict_path, "rb") as fh:
    token_dict = pickle.load(fh)
id2ens = {v: k for k, v in token_dict.items()}
pad_id = token_dict.get("<pad>", 0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
full_model = BertForMaskedLM.from_pretrained(a.model)
backbone = full_model.bert.to(device).eval()
del full_model
torch.cuda.empty_cache()

vocab_size = backbone.config.vocab_size
hidden_dim = backbone.config.hidden_size
layer_to_quant = backbone.config.num_hidden_layers + a.emb_layer
assert len(token_dict) == vocab_size, f"vocab mismatch: dict={len(token_dict)} vs model={vocab_size}"
print(f"model vocab={vocab_size}, dim={hidden_dim}, layer={layer_to_quant}/{backbone.config.num_hidden_layers}, device={device}")

# sort by length to minimise padding overhead; exact sum is order-invariant
lengths = np.asarray(ds["length"])
order = np.argsort(lengths)[::-1]
all_ids = ds["input_ids"]

sum_emb = torch.zeros((vocab_size, hidden_dim), dtype=torch.float64, device=device)
tok_cnt = torch.zeros(vocab_size, dtype=torch.long, device=device)

n_batches = (n_cells + a.batch - 1) // a.batch
print(f"streaming forward pass over {n_cells} cells ({n_batches} batches, batch={a.batch})...", flush=True)

with torch.inference_mode():
    for b_idx, start in enumerate(range(0, n_cells, a.batch), 1):
        idxs = order[start:start + a.batch]
        seqs = [all_ids[int(i)] for i in idxs]
        max_l = max(len(s) for s in seqs)

        inp = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        for r, s in enumerate(seqs):
            l = len(s)
            inp[r, :l] = torch.tensor(s, dtype=torch.long, device=device)
            msk[r, :l] = 1

        out = backbone(input_ids=inp, attention_mask=msk, output_hidden_states=True)
        hs = out.hidden_states[layer_to_quant]

        valid = msk.bool()
        flat_ids = inp[valid]
        flat_hs = hs[valid].to(torch.float64)
        sum_emb.index_add_(0, flat_ids, flat_hs)
        tok_cnt.index_add_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.long))

        if b_idx % 100 == 0 or b_idx == n_batches:
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            print(f"  batch {b_idx:4d}/{n_batches} | peak VRAM {vram_gb:.2f} GiB", flush=True)

cnt_cpu = tok_cnt.cpu().numpy()
sum_cpu = sum_emb.cpu().numpy()

ens_list, vec_list = [], []
for tid, c in enumerate(cnt_cpu):
    if c > 0:
        ens = id2ens.get(tid, "")
        if str(ens).startswith("ENSG"):
            ens_list.append(str(ens).split(".")[0])
            vec_list.append((sum_cpu[tid] / c).astype(np.float32))

E = pd.DataFrame(np.vstack(vec_list), index=ens_list)
print(f"gene embeddings: {E.shape}")

# ------------------------------------------------------------------ 4. map + validate
mat_dir = (a.matrix if not a.all_samples else
           next(os.path.join(a.matrix, s, "outs", "filtered_feature_bc_matrix")
                for s in sorted(os.listdir(a.matrix))
                if os.path.isdir(os.path.join(a.matrix, s, "outs", "filtered_feature_bc_matrix"))))
feat_file = os.path.join(mat_dir, "features.tsv.gz")
if not os.path.exists(feat_file):
    feat_file = os.path.join(mat_dir, "features.tsv")
ft = pd.read_csv(feat_file, sep="\t", header=None)
gid2sym = dict(zip([str(v).split(".")[0] for v in ft[0]], ft[1].astype(str)))

syms = pd.Series([gid2sym.get(i, i) for i in E.index], index=E.index).astype(str).str.upper()
X = E.values.astype(np.float32)

Xc = X - X.mean(0, keepdims=True)
Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)
rng = np.random.default_rng(0)

def fam_sim(prefix, nmin=5):
    idx = np.where(syms.str.startswith(prefix).values)[0]
    if len(idx) < nmin:
        return None
    S = Xn[idx] @ Xn[idx].T
    return S[np.triu_indices(len(idx), 1)].mean()

ri = rng.choice(len(Xn), size=(4000, 2))
base = float((Xn[ri[:, 0]] * Xn[ri[:, 1]]).sum(1).mean())
print(f"\nVALIDATION (centred cosine).  random pairs baseline {base:+.3f}")
ok = 0
for p in ["RPL", "RPS", "HIST1H", "PSM", "MRPL", "COX", "NDUF"]:
    v = fam_sim(p)
    if v is None:
        continue
    flag = "OK" if v > base + 0.05 else "weak"
    ok += v > base + 0.05
    print(f"  {p:8s} family mean cosine {v:+.3f}   {flag}")
if ok < 3:
    print("\n  *** FEWER THAN 3 FAMILIES SEPARATE FROM BASELINE ***")
    print("  The model/dictionary pairing is probably wrong. Do not use this file;")
    print("  send me this output and the --dict path instead.")

genes = [g.strip().upper() for g in open(a.genes) if g.strip()]
keep = syms.isin(set(genes)).values
print(f"\nBOGO overlap: {syms[keep].nunique()} of {len(genes)} ORFs "
      f"({100 * syms[keep].nunique() / len(genes):.1f}%)  <-- report this as coverage bias")

df = pd.DataFrame(X[keep])
df["sym"] = syms[keep].values
M = df.groupby("sym").mean()
np.savez_compressed(a.out, X=M.values.astype(np.float32),
                    genes=np.array(M.index, dtype=object),
                    source=np.array([f"Geneformer contextual, {n_cells} HeLa cells"],
                                    dtype=object))
print(f"wrote {a.out}  {M.shape}  ({os.path.getsize(a.out) / 1e6:.1f} MB)")
print("\nsend back the npz plus the VALIDATION block above")