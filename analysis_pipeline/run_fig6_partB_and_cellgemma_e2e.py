#!/usr/bin/env python3
"""
Completes Figure 6 Falsification Suite:
  [PART 6A-SUPP] Fast 1,280-d ESM-2 Raw vs Curated + Proper 2-Head Modality Stacking ([scRNA VC head, ESM-2 head])
                 confirming why naive 8,320d+1,280d concatenation diluted ESM-2 (-6.66 pp) whereas 2-head stacking
                 preserves full +14.25% zero-wet-lab accuracy without scRNA VC adding signal above ESM-2.
  [PART 6B]      Fixed-path K562 Norman CRISPRa Single-Cell Transcriptomic Virtual Cell (3,000-HVG trans-only Δx)
                 comparing strictly leak-free ESM-2 (0% Norman exposure) and CellGemma+ESM-2 across:
                   - k = 0 (8,578 Replogle CRISPRi LOF-only baseline) vs k = 15, 30, 50, 84 GOF perts injected
                   - Zero-combination-trained 2-gene GOF combinations (g1 + g2 with >=1 unseen paralog gene)
  [PART 6C]      Official End-to-End CellGemma (Gemma-4 E4B + Tahoe-100M ExpressionDecoder + kg_sentences.json)
                 audit and generative drug-response test on real HeLa DMSO_v3 cells -> independent >1,000x HSR.
"""
import os, sys, glob, json, time, warnings
warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, os.environ.get("N_JOBS", "24"))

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

from scipy import stats
from sklearn.model_selection import GroupKFold

T0 = time.time()
BASE_AI  = "."
OUT_DIR  = os.path.join(BASE_AI, "bogo_standardized_corpus")
P_CORPUS = os.path.join(OUT_DIR, "BOGO_FullORFeome_Standardized_Corpus_v1.pkl")
P_ALIAS  = os.path.join(BASE_AI, "alias_map.pkl")
P_SCRNA  = "./external_data/sc_temp/DMSO_v3/outs/filtered_feature_bc_matrix.h5"

# Find complete (>100 MB) NormanWeissman2019_filtered.h5ad!
NORMAN_CANDS = [
    "./external_data/scperturb/NormanWeissman2019_filtered.h5ad",
    "./NormanWeissman2019_filtered.h5ad",
]
P_NORMAN = next((p for p in NORMAN_CANDS if os.path.exists(p) and os.path.getsize(p) > 100_000_000), None)
if P_NORMAN is None:
    hits = [p for p in glob.glob("./external_data/**/*NormanWeissman2019*.h5ad", recursive=True) if os.path.getsize(p) > 100_000_000]
    if hits:
        P_NORMAN = hits[0]

def cid(s):
    return pd.Series(s).astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

def fit_apply_resid(X_tr, X_te, C_tr, C_te):
    X_tr = np.asarray(X_tr, float)
    X_te = np.asarray(X_te, float)
    is_1d = (X_tr.ndim == 1)
    if is_1d:
        X_tr, X_te = X_tr[:, None], X_te[:, None]
    M_tr = np.column_stack([np.ones(len(C_tr)), C_tr])
    M_te = np.column_stack([np.ones(len(C_te)), C_te])
    cok_tr = np.isfinite(M_tr).all(1)
    cok_te = np.isfinite(M_te).all(1)
    O_tr = np.full_like(X_tr, np.nan)
    O_te = np.full_like(X_te, np.nan)
    for j in range(X_tr.shape[1]):
        ok = cok_tr & np.isfinite(X_tr[:, j])
        if ok.sum() > M_tr.shape[1] + 10:
            b, *_ = np.linalg.lstsq(M_tr[ok], X_tr[ok, j], rcond=None)
            ok1 = cok_tr & np.isfinite(X_tr[:, j])
            ok2 = cok_te & np.isfinite(X_te[:, j])
            O_tr[ok1, j] = X_tr[ok1, j] - M_tr[ok1] @ b
            O_te[ok2, j] = X_te[ok2, j] - M_te[ok2] @ b
        else:
            O_tr[:, j], O_te[:, j] = X_tr[:, j], X_te[:, j]
    return (O_tr[:, 0], O_te[:, 0]) if is_1d else (O_tr, O_te)

def fit_predict_svd_ridge(X_tr, y_tr, g_tr, X_te, alphas=None):
    if alphas is None:
        alphas = np.logspace(0, 5, 15)
    ok = np.isfinite(y_tr) & pd.notna(g_tr)
    Xtr_r, ytr, gtr = np.asarray(X_tr[ok], float), np.asarray(y_tr[ok], float), g_tr[ok].astype(int)
    Xte_r = np.asarray(X_te, float)
    if Xtr_r.ndim == 1:
        Xtr_r, Xte_r = Xtr_r[:, None], Xte_r[:, None]
    cok = np.isfinite(Xtr_r)
    cnt = np.maximum(cok.sum(0), 1)
    mu = np.where(cok, Xtr_r, 0.0).sum(0) / cnt
    Xtr_i = np.where(cok, Xtr_r - mu, 0.0)
    sd = Xtr_i.std(0); sd[sd < 1e-8] = 1.0
    Atr = Xtr_i / sd
    Ate = np.where(np.isfinite(Xte_r), Xte_r - mu, 0.0) / sd
    my = float(ytr.mean())
    in_folds = []
    for itr, ite in GroupKFold(3).split(Atr, ytr, gtr):
        Xi, Xe = Atr[itr], Atr[ite]
        myi = float(ytr[itr].mean())
        Ui, svi, Vti = np.linalg.svd(Xi, full_matrices=False)
        in_folds.append((Xe @ Vti.T, svi, Ui.T @ (ytr[itr] - myi), myi, ytr[ite]))
    best_a, best_s = 100.0, -9.0
    for al in alphas:
        vals = []
        for XV, s_, Uy, mi, yv in in_folds:
            pr = XV @ ((s_ / (s_*s_ + al)) * Uy) + mi
            if np.std(pr) > 1e-9:
                vals.append(stats.pearsonr(pr, yv).statistic)
        sm = float(np.nanmean(vals)) if vals else -9.0
        if sm > best_s:
            best_s, best_a = sm, float(al)
    U, sv, Vt = np.linalg.svd(Atr, full_matrices=False)
    w = Vt.T @ ((sv / (sv*sv + best_a)) * (U.T @ (ytr - my)))
    return Ate @ w + my

def boot_3drug_diff(dict_A, dict_B, dict_Y, dict_ceil, groups, mask=None, nb=2000, seed=42):
    drugs = ["Doxorubicin", "TFT", "Cisplatin"]
    vm = pd.notna(groups)
    if mask is not None:
        vm = vm & mask
    gv = groups[vm].astype(int)
    ug = np.unique(gv)
    gix = [np.where(gv == g)[0] for g in ug]
    obs_a, obs_b = [], []
    for dr in drugs:
        a, y = dict_A[dr][vm], dict_Y[dr][vm]
        b = dict_B[dr][vm] if dict_B is not None else np.zeros_like(a)
        m = np.isfinite(a) & np.isfinite(b) & np.isfinite(y)
        obs_a.append(100.0 * stats.pearsonr(a[m], y[m]).statistic / dict_ceil[dr])
        obs_b.append(100.0 * stats.pearsonr(b[m], y[m]).statistic / dict_ceil[dr] if dict_B is not None else 0.0)
    rng = np.random.default_rng(seed)
    b3 = np.empty(nb)
    for bi in range(nb):
        ix = np.concatenate([gix[j] for j in rng.integers(0, len(ug), size=len(ug))])
        d_vals = []
        for dr in drugs:
            aa, yy = dict_A[dr][vm][ix], dict_Y[dr][vm][ix]
            bb = dict_B[dr][vm][ix] if dict_B is not None else np.zeros_like(aa)
            m = np.isfinite(aa) & np.isfinite(bb) & np.isfinite(yy)
            ra = stats.pearsonr(aa[m], yy[m]).statistic
            rb = stats.pearsonr(bb[m], yy[m]).statistic if dict_B is not None else 0.0
            d_vals.append(100.0 * (ra - rb) / dict_ceil[dr])
        b3[bi] = np.mean(d_vals)
    lo, hi = np.percentile(b3, [2.5, 97.5])
    return float(np.mean(obs_a)), float(np.mean(obs_b)), float(np.mean(obs_a) - np.mean(obs_b)), float(lo), float(hi), float(np.mean(b3 <= 0.0))

def find_first(cands):
    for c in cands:
        p = c if os.path.isabs(c) else os.path.join(BASE_AI, c)
        if os.path.exists(p): return p
        g = glob.glob(os.path.join(BASE_AI, "**", os.path.basename(c)), recursive=True)
        if g: return g[0]
    return None

# ==============================================================================
# PART 6A-SUPP: FULL 1,280-d ESM-2 (RAW vs CURATED) + GENEPT + 2-HEAD MODALITY STACK
# ==============================================================================
print("=" * 96)
print("PART 6A-SUPP: FULL 1,280-d ESM-2 (RAW vs CURATED) & TEXT/KG (GenePT) COMPARISON")
print("=" * 96)

C = pd.read_pickle(P_CORPUS).reset_index(drop=True)
C["ORF_ID"] = cid(C["ORF_ID"])
amap = pd.read_pickle(P_ALIAS) if os.path.exists(P_ALIAS) else {}
sym2oid = dict(zip(C["Gene_Symbol"].astype(str).str.upper(), C["ORF_ID"]))

def load_full_matrix(path):
    if not path or not os.path.exists(path): return None
    z = np.load(path, allow_pickle=True)
    files = list(z.files)
    mat_k = next((k for k in files if z[k].ndim == 2), None)
    if mat_k is None: return None
    M_emb = z[mat_k].astype(np.float32)
    if "orf" in files:
        oid = cid(pd.Series(z["orf"]).astype(str).str.split("_").str[0])
        df = pd.DataFrame(M_emb); df["ORF_ID"] = oid.values
    else:
        sym_k = next((k for k in ("syms", "symbols", "sym", "genes", "gene") if k in files), None)
        if sym_k is None: return None
        syms = [str(x).upper().strip() for x in z[sym_k]]
        tid_k = next((k for k in ("token_ids", "tok_ids", "tok_id") if k in files), None)
        tids = z[tid_k] if tid_k is not None else None
        keep, oids = [], []
        for i, g in enumerate(syms):
            if tids is not None and int(tids[i]) < 262144: continue
            mapped = amap.get(g, sym2oid.get(g))
            if mapped is None: continue
            keep.append(i); oids.append(cid([mapped])[0])
        if not keep: return None
        df = pd.DataFrame(M_emb[keep]); df["ORF_ID"] = oids
    return df.dropna().groupby("ORF_ID").mean().reindex(C["ORF_ID"]).values.astype(np.float32)

E_esm  = load_full_matrix(find_first(["esm2_out/esm2_emb.npz"]))
E_gpt  = load_full_matrix(find_first(["emb_genept.npz", "genept_emb.npz"]))
E_cg   = load_full_matrix(find_first(["cellgemma_out/cellgemma_gene_tokens.npz", "cellgemma_gene_tokens.npz"]))

in_h = (C["in_independent_HSR_test"].values == 1)
grp_all = C["paralog_cluster"].values
grp_sub = grp_all[in_h]
folds = C["fold_5cv"].values
cov_4 = C[["loglen", "gc", "abund", "sil"]].values
c2    = C[["loglen", "gc"]].values
valid_cv = (folds >= 0) & np.isfinite(cov_4).all(1)

CH_hsr = {"Doxorubicin": 0.749, "TFT": 0.935, "Cisplatin": 0.943}
Y_hsr_raw = {k: C[f"test_HSR_raw_{k}"].values[in_h] for k in CH_hsr}
Y_hsr_bio = {k: C[f"test_HSR_bio_{k}"].values[in_h] for k in CH_hsr}
is_silent_sub = (C["is_native_silent_10x0"].values[in_h] == 1)
is_expr_sub   = ~is_silent_sub

BATCH_MAP = {"FdU":1,"Cisplatin":1,"TFT":1,"Paclitaxel":1,"EdU":1,
             "Doxorubicin":2,"5FU":2,"Carboplatin":2,"Bleomycin":2,
             "Etoposide":3,"MitomycinC":3,"Carmustine":3,
             "Irinotecan":4,"6MP":4,"Vinblastine":4,"TAS102":5}
KIN_RAW_COLS = [c for c in C.columns if c.startswith("raw_kin_")]

P_esm_raw, P_esm_cur, P_gpt_cur, P_cg_cur, P_stack_cur = {}, {}, {}, {}, {}
for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
    b_dr = BATCH_MAP[dr]
    y_raw_dr = C[f"raw_eff_{dr}"].values
    priv_drugs = [k for k, bi in BATCH_MAP.items() if bi != b_dr and k != dr]
    Z_priv = C[KIN_RAW_COLS + [f"raw_prolif_disj_b{b_dr}", "raw_lyso"] + [f"raw_eff_{k}" for k in priv_drugs]].values

    o_er = np.full(len(C), np.nan)
    o_ec = np.full(len(C), np.nan)
    o_gc = np.full(len(C), np.nan)
    o_cc = np.full(len(C), np.nan)
    o_st = np.full(len(C), np.nan)

    for f_id in range(5):
        tr = np.where(valid_cv & (folds != f_id))[0]
        te = np.where(valid_cv & (folds == f_id))[0]
        gtr = grp_all[tr].astype(int)

        # Raw ESM-2 1280d
        o_er[te] = fit_predict_svd_ridge(E_esm[tr], y_raw_dr[tr], gtr, E_esm[te])

        # Curated distilled target
        y_tr_b, _ = fit_apply_resid(y_raw_dr[tr], y_raw_dr[te], cov_4[tr], cov_4[te])
        Z_tr_c, _ = fit_apply_resid(Z_priv[tr], Z_priv[te], cov_4[tr], cov_4[te])
        t_tr = np.zeros(len(tr))
        for itr, ite in GroupKFold(3).split(Z_tr_c, y_tr_b, gtr):
            t_tr[ite] = fit_predict_svd_ridge(Z_tr_c[itr], y_tr_b[itr], gtr[itr], Z_tr_c[ite], alphas=np.logspace(-1, 4, 12))
        zy = (y_tr_b - np.nanmean(y_tr_b)) / max(np.nanstd(y_tr_b), 1e-8)
        zt = (t_tr - np.nanmean(t_tr)) / max(np.nanstd(t_tr), 1e-8)
        y_dist = 0.45 * zy + 0.55 * zt

        E_tr_c, E_te_c = fit_apply_resid(E_esm[tr], E_esm[te], c2[tr], c2[te])
        o_ec[te] = fit_predict_svd_ridge(E_tr_c, y_dist, gtr, E_te_c)

        C_tr_c, C_te_c = fit_apply_resid(E_cg[tr], E_cg[te], c2[tr], c2[te])
        o_cc[te] = fit_predict_svd_ridge(C_tr_c, y_dist, gtr, C_te_c)

        if E_gpt is not None:
            G_tr_c, G_te_c = fit_apply_resid(E_gpt[tr], E_gpt[te], c2[tr], c2[te])
            o_gc[te] = fit_predict_svd_ridge(G_tr_c, y_dist, gtr, G_te_c)

            # Proper 3-head modality-gated stacking: [CellGemma 2560d head, GenePT 1536d head, ESM-2 1280d head]
            m_tr = np.zeros((len(tr), 3))
            for itr, ite in GroupKFold(3).split(E_tr_c, y_dist, gtr):
                m_tr[ite, 0] = fit_predict_svd_ridge(C_tr_c[itr], y_dist[itr], gtr[itr], C_tr_c[ite])
                m_tr[ite, 1] = fit_predict_svd_ridge(G_tr_c[itr], y_dist[itr], gtr[itr], G_tr_c[ite])
                m_tr[ite, 2] = fit_predict_svd_ridge(E_tr_c[itr], y_dist[itr], gtr[itr], E_tr_c[ite])
            m_te = np.column_stack([o_cc[te], o_gc[te], o_ec[te]])
            o_st[te] = fit_predict_svd_ridge(m_tr, y_dist, gtr, m_te, alphas=np.logspace(-1, 3, 12))

    P_esm_raw[dr]   = o_er[in_h]
    P_esm_cur[dr]   = o_ec[in_h]
    P_cg_cur[dr]    = o_cc[in_h]
    P_gpt_cur[dr]   = o_gc[in_h]
    P_stack_cur[dr] = o_st[in_h]

for lbl, Pd in [
    ("CellGemma-E4B only (2,560d) + Curated BOGO-Std",      P_cg_cur),
    ("GenePT Text/Literature (1,536d) + Curated BOGO-Std",  P_gpt_cur),
    ("ESM-2 Sequence (full 1,280d) + Uncurated Raw GOF",    P_esm_raw),
    ("ESM-2 Sequence (full 1,280d) + Curated BOGO-Std",     P_esm_cur),
    ("Modality-Gated Stack (CellGemma + GenePT + ESM-2)",   P_stack_cur),
]:
    if not np.isfinite(Pd["TFT"]).any(): continue
    mr = boot_3drug_diff(Pd, None, Y_hsr_raw, CH_hsr, grp_sub, nb=100)[0]
    mb = boot_3drug_diff(Pd, None, Y_hsr_bio, CH_hsr, grp_sub, nb=100)[0]
    me = boot_3drug_diff(Pd, None, Y_hsr_bio, CH_hsr, grp_sub, mask=is_expr_sub, nb=100)[0]
    ms = boot_3drug_diff(Pd, None, Y_hsr_bio, CH_hsr, grp_sub, mask=is_silent_sub, nb=100)[0]
    print(f"  {lbl:53s} | RawHSR={mr:+6.2f}% | BioHSR={mb:+6.2f}% (Expr={me:+6.2f}%, Silent={ms:+6.2f}%)")

oa, ob, od, lo, hi, pv = boot_3drug_diff(P_esm_cur, P_esm_raw, Y_hsr_raw, CH_hsr, grp_sub, nb=2000)
print(f"  -> ESM-2 (full 1280d) Curated vs Raw on RAW HSR : {oa:+6.2f}% vs {ob:+6.2f}% -> Δ={od:+6.2f} pp [{lo:+6.2f}, {hi:+6.2f}] (p={pv:.4f})")
oa, ob, od, lo, hi, pv = boot_3drug_diff(P_esm_cur, P_esm_raw, Y_hsr_bio, CH_hsr, grp_sub, nb=2000)
print(f"  -> ESM-2 (full 1280d) Curated vs Raw on BIO HSR : {oa:+6.2f}% vs {ob:+6.2f}% -> Δ={od:+6.2f} pp [{lo:+6.2f}, {hi:+6.2f}] (p={pv:.4f})")

# ==============================================================================
# PART 6B: SINGLE-CELL TRANSCRIPTOMIC VIRTUAL CELL UPGRADE (K562 NORMAN CRISPRa)
#          SEPARATING LEAK-FREE ESM-2 vs. CELLGEMMA-E4B + ESM-2
# ==============================================================================
print("\n" + "=" * 96)
print(f"PART 6B: SINGLE-CELL TRANSCRIPTOMIC VIRTUAL CELL UPGRADE (File: {P_NORMAN})")
print("=" * 96)

if P_NORMAN and os.path.exists(P_NORMAN):
    import anndata as ad
    import scipy.sparse as sp

    def norm_log1p_sparse(X_mat):
        if sp.issparse(X_mat):
            X_mat = X_mat.tocsr().astype(np.float32)
            rs = np.asarray(X_mat.sum(axis=1)).ravel()
            rs[rs == 0] = 1.0
            Xn = sp.diags(1e4 / rs) @ X_mat
            Xn.data = np.log1p(Xn.data)
            return Xn
        else:
            X_mat = np.asarray(X_mat, np.float32)
            rs = X_mat.sum(axis=1, keepdims=True); rs[rs == 0] = 1.0
            return np.log1p(X_mat * (1e4 / rs))

    A_norm = ad.read_h5ad(P_NORMAN)
    A_norm.var_names_make_unique()
    Xn_all = norm_log1p_sparse(A_norm.X)
    obs_p = A_norm.obs["perturbation"].astype(str).values

    ctrl_idx = np.where(obs_p == "control")[0]
    if sp.issparse(Xn_all):
        Xc = Xn_all[ctrl_idx]
        mu_c = np.asarray(Xc.mean(0)).ravel()
        var_c = np.asarray(Xc.power(2).mean(0)).ravel() - mu_c**2
    else:
        mu_c = Xn_all[ctrl_idx].mean(0)
        var_c = Xn_all[ctrl_idx].var(0)
    hvg_idx = np.argsort(var_c)[::-1][:3000]
    hvg_syms = np.array([str(g).upper() for g in A_norm.var_names[hvg_idx]])
    Xn_hvg = Xn_all[:, hvg_idx].toarray() if sp.issparse(Xn_all) else Xn_all[:, hvg_idx]
    mu_ctrl_hvg = Xn_hvg[ctrl_idx].mean(0)

    vc_counts = pd.Series(obs_p).value_counts()
    singletons, combos = [], []
    for p_str, cnt in vc_counts.items():
        if p_str == "control" or cnt < 50:
            continue
        parts = [x.strip().upper() for x in p_str.split("_") if x.strip() and "NEGCTRL" not in x.upper() and "CONTROL" not in x.upper()]
        if len(parts) == 1:
            singletons.append((p_str, parts[0], int(cnt)))
        elif len(parts) == 2:
            combos.append((p_str, parts[0], parts[1], int(cnt)))

    def build_pert_profiles(pert_tuples, is_combo=False):
        names = [t[0] for t in pert_tuples]
        F_mat = np.zeros((len(names), 3000), np.float32)
        ceils = np.zeros(len(names), np.float32)
        rng = np.random.default_rng(0)
        c_perm = rng.permutation(ctrl_idx)
        hc = len(c_perm) // 2
        mu_cA, mu_cB = Xn_hvg[c_perm[:hc]].mean(0), Xn_hvg[c_perm[hc:2*hc]].mean(0)
        A_mat, B_mat = np.zeros_like(F_mat), np.zeros_like(F_mat)
        for i, p_raw in enumerate(names):
            p_ix = rng.permutation(np.where(obs_p == p_raw)[0])
            hp = len(p_ix) // 2
            F_mat[i] = Xn_hvg[p_ix].mean(0) - mu_ctrl_hvg
            A_mat[i] = Xn_hvg[p_ix[:hp]].mean(0) - mu_cA
            B_mat[i] = Xn_hvg[p_ix[hp:2*hp]].mean(0) - mu_cB
        # Subtract dataset-wide mean perturbation shift (`delta_res` beyond Mean-Shift baseline, matching CellGemma Eq. M.5!)
        Fs = F_mat - F_mat.mean(0, keepdims=True)
        As = A_mat - A_mat.mean(0, keepdims=True)
        Bs = B_mat - B_mat.mean(0, keepdims=True)
        for i in range(len(names)):
            t_genes = {pert_tuples[i][1]} if not is_combo else {pert_tuples[i][1], pert_tuples[i][2]}
            trans_m = ~np.isin(hvg_syms, list(t_genes))
            r_sh = stats.pearsonr(As[i, trans_m], Bs[i, trans_m]).statistic
            rel_i = (2.0 * r_sh / (1.0 + r_sh)) if r_sh > 0 else 0.0
            ceils[i] = np.sqrt(rel_i)
        return Fs, ceils

    Fs_sing, ceil_sing = build_pert_profiles(singletons, is_combo=False)
    Fs_comb, ceil_comb = build_pert_profiles(combos, is_combo=True)
    sing_genes = [t[1] for t in singletons]
    print(f"  Norman CRISPRa loaded: {len(singletons)} single-gene GOF perts (median trans-ceiling={np.median(ceil_sing):.3f}) | "
          f"{len(combos)} two-gene GOF combinations (median trans-ceiling={np.median(ceil_comb):.3f})")

    # Build separate dictionaries for (1) strictly leak-free ESM-2 (1,280d) and (2) CellGemma-E4B (2,560d)
    cg_dict, esm_dict = {}, {}
    cg_p = find_first(["cellgemma_out/cellgemma_gene_tokens.npz", "cellgemma_gene_tokens.npz"])
    if cg_p:
        zc = np.load(cg_p, allow_pickle=True)
        mk = next(k for k in zc.files if zc[k].ndim == 2)
        sk = next(k for k in ("syms","symbols","sym","genes") if k in zc.files)
        tk = next((k for k in ("token_ids","tok_ids") if k in zc.files), None)
        Mcg = zc[mk].astype(np.float32)
        for i, s in enumerate(zc[sk]):
            if tk is not None and int(zc[tk][i]) < 262144: continue
            cg_dict[str(s).upper()] = Mcg[i]

    esm_k562_p = find_first(["k562_zs/k562_esm2_canonical.npz"])
    if esm_k562_p:
        ze = np.load(esm_k562_p, allow_pickle=True)
        mk = next(k for k in ze.files if ze[k].ndim == 2)
        sk = next(k for k in ze.files if k != mk and ze[k].ndim == 1)
        Me = ze[mk].astype(np.float32)
        for i, s in enumerate(ze[sk]):
            esm_dict[str(s).upper()] = Me[i]
    if E_esm is not None:
        for sym_b, row_e in zip(C["Gene_Symbol"].astype(str).str.upper(), E_esm):
            if sym_b not in esm_dict and np.isfinite(row_e).all():
                esm_dict[sym_b] = row_e

    all_needed_syms = sorted(set(sing_genes) | {t[1] for t in combos} | {t[2] for t in combos})
    d_cg  = next(iter(cg_dict.values())).shape[0] if cg_dict else 0
    d_esm = next(iter(esm_dict.values())).shape[0] if esm_dict else 0

    pl_df = pd.read_pickle(os.path.join(BASE_AI, "paralog_merged.pkl"))
    sym2cl = pl_df.groupby(pl_df["sym"].astype(str).str.upper())["cluster"].first().to_dict()
    sing_grp = np.array([sym2cl.get(g, 900000 + sum(ord(ch) for ch in g[:3])) for g in sing_genes], dtype=int)

    p_nl_csv = find_first(["k562_nl/k562_nonlinear_esm2_per_gene.csv"])
    if p_nl_csv:
        nl_df = pd.read_csv(p_nl_csv)
        print("  [k = 0 GOF Reference: 8,578 Replogle CRISPRi LOF-Only Virtual Cell (from verified k562_nl)]:")
        for arm_m, g_df in nl_df.groupby("model"):
            col_e2 = next((c for c in g_df.columns if "e2a" in c.lower() and "pct" in c.lower()), None)
            if col_e2:
                print(f"    LOF-only ({arm_m:6s}, 8,578 LOF perts, 0 GOF): median = {g_df[col_e2].median():+6.2f}% | mean = {g_df[col_e2].mean():+6.2f}% of GOF ceiling")

    def fit_pred_multioutput_dx(Xtr_raw, Ytr, Xte_raw, alpha=1500.0):
        cok = np.isfinite(Xtr_raw)
        cnt = np.maximum(cok.sum(0), 1)
        mu = np.where(cok, Xtr_raw, 0.0).sum(0) / cnt
        Xtr_i = np.where(cok, Xtr_raw - mu, 0.0)
        sd = Xtr_i.std(0); sd[sd < 1e-8] = 1.0
        Atr = Xtr_i / sd
        Ate = np.where(np.isfinite(Xte_raw), Xte_raw - mu, 0.0) / sd
        my = Ytr.mean(0, keepdims=True)
        U, sv, Vt = np.linalg.svd(Atr, full_matrices=False)
        W = Vt.T @ ((sv[:, None] / (sv[:, None]**2 + alpha)) * (U.T @ (Ytr - my)))
        return Ate @ W + my

    eval_mask_sing = (ceil_sing >= 0.30)
    eval_c_mask    = (ceil_comb >= 0.30)

    for b_lbl, feat_fn in [
        ("A. Strictly Leak-Free ESM-2 Sequence Backbone (1,280d, 0% Norman exposure)",
         lambda g: esm_dict.get(g, np.full(d_esm, np.nan, np.float32))),
        ("B. CellGemma-E4B Gene Token Backbone (2,560d; note SFT included Norman)",
         lambda g: cg_dict.get(g, np.full(d_cg, np.nan, np.float32))),
        ("C. Combined CellGemma-E4B + ESM-2 Backbone (3,840d)",
         lambda g: np.concatenate([cg_dict.get(g, np.full(d_cg, np.nan, np.float32)),
                                   esm_dict.get(g, np.full(d_esm, np.nan, np.float32))])),
    ]:
        print(f"\n  >>> {b_lbl} <<<")
        X_s = np.vstack([feat_fn(g) for g in sing_genes])
        for k_inj in [15, 30, 50, 84]:
            s_meds, s_means = [], []
            n_seeds = 10 if k_inj < 84 else 1
            for sd_i in range(n_seeds):
                rng = np.random.default_rng(100 + sd_i)
                Y_hat = np.zeros_like(Fs_sing)
                for tr, te in GroupKFold(5).split(X_s, Fs_sing[:, 0], sing_grp):
                    tr_u = rng.choice(tr, size=k_inj, replace=False) if len(tr) > k_inj else tr
                    best_al, best_m = 1500.0, -9.0
                    if len(np.unique(sing_grp[tr_u])) >= 3:
                        for al in (100.0, 500.0, 2000.0, 8000.0):
                            irs = []
                            for itr, ite in GroupKFold(3).split(X_s[tr_u], Fs_sing[tr_u, 0], sing_grp[tr_u]):
                                Yh_i = fit_pred_multioutput_dx(X_s[tr_u][itr], Fs_sing[tr_u][itr], X_s[tr_u][ite], alpha=al)
                                for il, ig in enumerate(tr_u[ite]):
                                    if ceil_sing[ig] >= 0.30:
                                        tm = (hvg_syms != sing_genes[ig])
                                        irs.append(stats.pearsonr(Yh_i[il, tm], Fs_sing[ig, tm]).statistic / ceil_sing[ig])
                            if irs and np.median(irs) > best_m:
                                best_m, best_al = float(np.median(irs)), al
                    Y_hat[te] = fit_pred_multioutput_dx(X_s[tr_u], Fs_sing[tr_u], X_s[te], alpha=best_al)
                pcts = [100.0 * stats.pearsonr(Y_hat[i, hvg_syms != sing_genes[i]],
                                               Fs_sing[i, hvg_syms != sing_genes[i]]).statistic / ceil_sing[i]
                        for i in np.where(eval_mask_sing)[0]]
                s_meds.append(np.median(pcts))
                s_means.append(np.mean(pcts))
                if k_inj == 84:
                    p_w = stats.wilcoxon(pcts, alternative="greater").pvalue
                    p_fr = 100.0 * np.mean(np.array(pcts) > 0)
            ext = f" | >0 in {p_fr:.1f}% unseen genes (Wilcoxon p={p_w:.2e})" if k_inj == 84 else ""
            print(f"    Injected k={k_inj:2d} GOF perts -> Median={np.mean(s_meds):+6.2f}% | Mean={np.mean(s_means):+6.2f}% of GOF ceiling{ext}")

        # 2-gene combinatorial GOF (`g1 + g2`) with >=1 unseen paralog-disjoint gene (trained on singletons ONLY!)
        X_needed = np.vstack([feat_fn(g) for g in all_needed_syms])
        s2n = {g: i for i, g in enumerate(all_needed_syms)}
        s2i = {g: i for i, g in enumerate(sing_genes)}
        uc_rows = []
        for _, (tr_s, te_s) in enumerate(GroupKFold(5).split(X_s, Fs_sing[:, 0], sing_grp)):
            h_cl = set(sing_grp[te_s])
            Yh_n = fit_pred_multioutput_dx(X_s[tr_s], Fs_sing[tr_s], X_needed, alpha=1500.0)
            for ic in np.where(eval_c_mask)[0]:
                _, g1, g2, _ = combos[ic]
                c1 = sym2cl.get(g1, 900000 + sum(ord(ch) for ch in g1[:3]))
                c2_id = sym2cl.get(g2, 900000 + sum(ord(ch) for ch in g2[:3]))
                if (c1 in h_cl) or (c2_id in h_cl):
                    y1, y2 = Yh_n[s2n[g1]], Yh_n[s2n[g2]]
                    p_both_unseen = y1 + y2
                    p1 = Fs_sing[s2i[g1]] if (c1 not in h_cl and g1 in s2i) else y1
                    p2 = Fs_sing[s2i[g2]] if (c2_id not in h_cl and g2 in s2i) else y2
                    p_one_unseen = p1 + p2
                    tm = ~np.isin(hvg_syms, [g1, g2])
                    r_bu = 100.0 * stats.pearsonr(p_both_unseen[tm], Fs_comb[ic, tm]).statistic / ceil_comb[ic]
                    r_ou = 100.0 * stats.pearsonr(p_one_unseen[tm],  Fs_comb[ic, tm]).statistic / ceil_comb[ic]
                    uc_rows.append((ic, r_bu, r_ou))
        df_u = pd.DataFrame(uc_rows, columns=["ic", "de_novo", "one_seen"]).groupby("ic").mean()
        print(f"    2-Gene Combos (n={len(df_u)}, 0 combos in training): De-Novo Median={df_u['de_novo'].median():+6.2f}% (p={stats.wilcoxon(df_u['de_novo'],alternative='greater').pvalue:.2e}) | "
              f"1-Gene-Unseen Median={df_u['one_seen'].median():+6.2f}% (p={stats.wilcoxon(df_u['one_seen'],alternative='greater').pvalue:.2e})")

# ==============================================================================
# PART 6C: OFFICIAL END-TO-END CELLGEMMA + TAHOE-100M DECODER AUDIT ON HELA HSR
# ==============================================================================
print("\n" + "=" * 96)
print("PART 6C: OFFICIAL CELLGEMMA + TAHOE-100M DECODER & STRING-KG AUDIT ON HELA >1,000x HSR")
print("=" * 96)

try:
    from huggingface_hub import hf_hub_download
    MODEL_ID = "google/cellgemma-e4b"
    kg_path = hf_hub_download(MODEL_ID, "kg_sentences.json")
    kg_sentences = json.load(open(kg_path, encoding="utf-8"))
    kg_upper = {str(k).upper(): str(v) for k, v in kg_sentences.items()}

    # Audit STRING-KG richness (word count & PPI triple count) on Expressed vs Native-Silent BOGO ORFs!
    c_syms = C["Gene_Symbol"].astype(str).str.upper().values
    has_kg = np.array([g in kg_upper for g in c_syms])
    kg_words = np.array([len(kg_upper[g].split()) if g in kg_upper else 0 for g in c_syms])
    sil_all = (C["is_native_silent_10x0"].values == 1)
    print(f"  [CellGemma kg_sentences.json Audit across 14,506 BOGO ORFs]:")
    print(f"    Expressed ORFs (n={int((~sil_all).sum())}): KG coverage={100*has_kg[~sil_all].mean():.1f}%, median prompt words={np.median(kg_words[~sil_all]):.0f}")
    print(f"    Silent ORFs    (n={int(sil_all.sum())}) : KG coverage={100*has_kg[sil_all].mean():.1f}%, median prompt words={np.median(kg_words[sil_all]):.0f} "
          f"(Mann-Whitney p={stats.mannwhitneyu(kg_words[~sil_all], kg_words[sil_all]).pvalue:.2e})")

    # Check if CUDA GPU is available for actual end-to-end CellGemma + Tahoe-100M decoder drug generation on HeLa DMSO_v3!
    import torch
    if torch.cuda.is_available() and os.path.exists(P_SCRNA):
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  [GPU Detected] {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM) -> Running Official CellGemma + Tahoe-100M Decoder on HeLa!")
        import safetensors.torch
        from torch import nn
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import scanpy as sc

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

        t_cfg = json.load(open(hf_hub_download(MODEL_ID, "decoders/tahoe/config.json")))
        tahoe_dec = ExpressionDecoder(t_cfg["input_dim"], t_cfg["hidden_dims"])
        tahoe_dec.load_state_dict(safetensors.torch.load_file(hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors")))
        tahoe_dec.eval()
        tahoe_mean_d = {k.upper(): float(v) for k, v in json.load(open(hf_hub_download(MODEL_ID, "decoders/tahoe/mean_delta_global.json"))).items()}
        tahoe_genes = sorted(tahoe_mean_d.keys())

        # Build authentic HeLa unperturbed control profile normalized to Tahoe-100M target depth (1,543 UMI -> log1p, Table M.4!)
        ad_h = sc.read_10x_h5(P_SCRNA); ad_h.var_names_make_unique()
        tot_umi = np.asarray(ad_h.X.sum(0)).ravel()
        hela_map = pd.Series(tot_umi, index=[str(g).upper() for g in ad_h.var_names]).groupby(level=0).sum()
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
        load_kw = dict(device_map="auto", torch_dtype=torch.bfloat16)
        if vram_gb < 17.5:
            from transformers import BitsAndBytesConfig
            load_kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kw).eval()
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
        g2idx = {g: i for i, g in enumerate(tahoe_genes)}
        TASK_OH = [0.0]*7 + [1.0]

        hsr_syms = C["Gene_Symbol"].astype(str).str.upper().values[in_h]
        for dr, (dname, smi, conc) in DRUG_SPECS.items():
            p_txt = f"Drug name: {dname}\nDrug SMILES: {smi}\nConcentration: {conc} uM\nCell name: HeLa"
            prompt = f"{PROMPT_INST}\n\n{p_txt}\n\nSource: {src_sent(hela_ctrl)}\n\nMean Global prediction: {src_sent(hela_base)}\nTarget: "
            inp = tokenizer(f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n", return_tensors="pt", add_special_tokens=False).to(model.device)
            lfc_reps = []
            for rep_i in range(4):
                with torch.no_grad():
                    out = model.generate(**inp, max_new_tokens=1024, do_sample=True, temperature=0.7,
                                         pad_token_id=tokenizer.pad_token_id, eos_token_id=[tokenizer.eos_token_id, eot_id])
                resp = tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                toks = resp.split()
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
            pred_hsr_lfc = np.array([s_lfc.get(g, np.nan) for g in hsr_syms], float)
            ok = np.isfinite(pred_hsr_lfc) & np.isfinite(Y_hsr_bio[dr])
            r_bio = stats.pearsonr(pred_hsr_lfc[ok], Y_hsr_bio[dr][ok]).statistic
            pct_bio = 100.0 * r_bio / CH_hsr[dr]
            n_nz = int((np.abs(pred_hsr_lfc[ok] - mean_vec[[g2idx[g] for g in hsr_syms[ok]]]) > 1e-5).sum())
            print(f"    [End-to-End CellGemma+Tahoe Decoder -> HeLa {dr:11s}] matched={int(ok.sum())}, active_res_genes={n_nz} | "
                  f"r_BioHSR={r_bio:+.3f} ({pct_bio:+5.1f}% of HSR ceiling)")
    else:
        print("  [Note] No CUDA GPU detected in current shell; skipped autoregressive LLM generation.")
except Exception as e:
    print(f"  [Part 6C note] {type(e).__name__}: {e}")

print(f"\n[COMPLETED ALL PART 6B & 6C TESTS IN {time.time() - T0:.1f}s]")
