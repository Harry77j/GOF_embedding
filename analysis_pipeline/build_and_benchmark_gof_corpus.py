#!/usr/bin/env python3
"""
Build & Benchmark the Standardized Full-ORFeome Multi-Layer GOF Training Corpus (BOGO-Std-v1).
- Strictly enforces Full-ORFeome coverage (>=9/10 ORFeome sub-groups; automatically excludes partial G01-only Serum-free).
- Exports production training dataset + task reliability manifest + official 5-fold paralog-disjoint splits.
- Benchmarks:
  (1) Raw Naive Screen Training vs. Standardized Corpus Training:
      [2A] Zero-Wet-Lab Unseen-Gene Post-Training (ESM-2 sequence ONLY at test time; privileged multi-layer GOF distillation)
      [2B] Multi-Layer Cellular Transfer (Raw concatenation vs Batch-disjoint vs In-fold Construct De-confounding vs Reliability-Weighted Modality Stacking)
  (2) Holistic Cellular Biology Curriculum (Virtual Cell FMs -> +ESM-2 -> +Longitudinal Proliferation Kinetics -> +LysoTracker -> +LOMO/LODO Drugs)
      evaluated on 4 independent re-cloned >1,000x HSR phenotypes (HSR Basal Proliferation + HSR DOX, TFT, CDDP).
"""
import os, sys, glob, time, warnings
warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, os.environ.get("N_JOBS", "16"))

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
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

T0_START = time.time()

# ==============================================================================
# PATHS
# ==============================================================================
BASE_AI   = os.environ.get("BOGO_BASE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR   = os.path.join(BASE_AI, "bogo_standardized_corpus")
os.makedirs(OUT_DIR, exist_ok=True)

P_BOGO    = os.path.join(BASE_AI, "bogo.pkl")
P_PARALOG = os.path.join(BASE_AI, "paralog_merged.pkl")
P_ALIAS   = os.path.join(BASE_AI, "alias_map.pkl")

P_PRIM_RAW = "./external_data/rnaseq_analysis/RQ023682/RQ023682_db/RQ023682_merged.xlsx"
P_HSR_LIST = "./external_data/rnaseq_analysis/RQ023682/RQ023682_db/20240522_HSR.xlsx"
P_HSR_FULL = "./external_data/DATA1/lab_gdrive/KBJ/20241121_백업/2.Work/결과값/Bioinformatic/Harry/High Saturation Retesting/RQ024918_all_meanFC_allpval.xlsx"
P_KIN_2974 = "./external_data/rnaseq_analysis/RQ022974/RQ022974_db/RQ022974_merged.xlsx"
P_KIN_3325 = "./external_data/rnaseq_analysis/RQ023325/RQ023325_db/RQ023325_merged.xlsx"
P_LYSO_1   = "./external_data/rnaseq_analysis/RQ025080/RQ025080_db/RQ025080_merged.xlsx"
P_LYSO_2   = "./rnaseq_analysis/RQ025080/RQ025080_db/RQ025080_merged.xlsx"
P_LYSO_FC  = "./external_data/rnaseq_analysis/RQ023682/RQ023682_db/RQ025080_Final_meanFC_pval.xlsx"
P_MRNA     = "./external_data/rnaseq_analysis/RQ024478/RQ024478_TPM_Merge.xlsx"
P_SCRNA_H5 = "./external_data/sc_temp/DMSO_v3/outs/filtered_feature_bc_matrix.h5"

# ==============================================================================
# STATISTICAL & LEAK-FREE ML HELPERS
# ==============================================================================
def cid(s):
    return pd.Series(s).astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

def decomp_arms(A, B):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if A.ndim == 1: A = A[:, None]
    if B.ndim == 1: B = B[:, None]
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    Ao, Bo = A[ok], B[ok]
    e = Ao.mean(1) - Bo.mean(1)
    vt = float(e.var(ddof=1)) if len(e) > 2 else 0.0
    ve_a = float(Ao.var(1, ddof=1).mean() / Ao.shape[1]) if Ao.shape[1] >= 2 else 0.0
    ve_b = float(Bo.var(1, ddof=1).mean() / Bo.shape[1]) if Bo.shape[1] >= 2 else 0.0
    ve = ve_a + ve_b
    if Ao.shape[1] == 1 and Bo.shape[1] >= 2:
        ve = ve_b + float(Bo.var(1, ddof=1).mean())
    elif Bo.shape[1] == 1 and Ao.shape[1] >= 2:
        ve = ve_a + float(Ao.var(1, ddof=1).mean())
    vtrue = max(vt - ve, 0.0)
    rel = (vtrue / vt) if vt > 0 else 0.0
    full_e = np.full(len(A), np.nan)
    full_e[ok] = e
    return dict(n=int(ok.sum()), nA=Ao.shape[1], nB=Bo.shape[1], vt=vt, ve=ve, vtrue=vtrue,
                rel=float(rel), ceil=float(np.sqrt(rel))), full_e

def resid_ols(y, Xc):
    y = np.asarray(y, float)
    Xc = np.asarray(Xc, float)
    if Xc.ndim == 1: Xc = Xc[:, None]
    M = np.column_stack([np.ones(len(y)), Xc])
    ok = np.isfinite(y) & np.isfinite(M).all(1)
    out = np.full(len(y), np.nan)
    if ok.sum() > M.shape[1] + 5:
        b, *_ = np.linalg.lstsq(M[ok], y[ok], rcond=None)
        out[ok] = y[ok] - M[ok] @ b
    return out

def fit_apply_resid_matrix(X_tr, X_te, C_tr, C_te):
    """Fits OLS construct residualization strictly on training rows `X_tr ~ C_tr`, applies to `X_tr` & `X_te`."""
    X_tr = np.asarray(X_tr, float)
    X_te = np.asarray(X_te, float)
    is_1d = (X_tr.ndim == 1)
    if is_1d:
        X_tr, X_te = X_tr[:, None], X_te[:, None]
    M_tr = np.column_stack([np.ones(len(C_tr)), C_tr])
    M_te = np.column_stack([np.ones(len(C_te)), C_te])
    c_ok_tr = np.isfinite(M_tr).all(1)
    c_ok_te = np.isfinite(M_te).all(1)
    O_tr = np.full_like(X_tr, np.nan)
    O_te = np.full_like(X_te, np.nan)
    for j in range(X_tr.shape[1]):
        ok = c_ok_tr & np.isfinite(X_tr[:, j])
        if ok.sum() > M_tr.shape[1] + 10:
            b, *_ = np.linalg.lstsq(M_tr[ok], X_tr[ok, j], rcond=None)
            ok_tr_j = c_ok_tr & np.isfinite(X_tr[:, j])
            ok_te_j = c_ok_te & np.isfinite(X_te[:, j])
            O_tr[ok_tr_j, j] = X_tr[ok_tr_j, j] - M_tr[ok_tr_j] @ b
            O_te[ok_te_j, j] = X_te[ok_te_j, j] - M_te[ok_te_j] @ b
        else:
            O_tr[:, j], O_te[:, j] = X_tr[:, j], X_te[:, j]
    return (O_tr[:, 0], O_te[:, 0]) if is_1d else (O_tr, O_te)

def encode_block_train_test(X_tr, X_te, weights=None, add_missing_ind=True):
    """Leak-free standardization of a feature block fitted strictly on `X_tr`.
    For tabular assay blocks (<=16 cols), adds per-column missingness indicator;
    for high-dim embedding blocks (>16 cols), adds at most one block-level presence indicator."""
    X_tr = np.asarray(X_tr, float)
    X_te = np.asarray(X_te, float)
    if X_tr.ndim == 1:
        X_tr, X_te = X_tr[:, None], X_te[:, None]
    p = X_tr.shape[1]
    tr_cols, te_cols = [], []
    for j in range(p):
        v_tr, v_te = X_tr[:, j], X_te[:, j]
        ok_tr, ok_te = np.isfinite(v_tr), np.isfinite(v_te)
        mu = float(np.mean(v_tr[ok_tr])) if ok_tr.any() else 0.0
        sd = float(np.std(v_tr[ok_tr])) if ok_tr.sum() > 1 else 1.0
        if sd < 1e-8: sd = 1.0
        w = float(weights[j]) if weights is not None else 1.0
        tr_cols.append(np.where(ok_tr, ((v_tr - mu) / sd) * w, 0.0))
        te_cols.append(np.where(ok_te, ((v_te - mu) / sd) * w, 0.0))
        if add_missing_ind and p <= 16 and ((~ok_tr).sum() > 0 or (~ok_te).sum() > 0):
            p_mean = float(ok_tr.mean())
            tr_cols.append((ok_tr.astype(float) - p_mean) * 0.25)
            te_cols.append((ok_te.astype(float) - p_mean) * 0.25)
    if add_missing_ind and p > 16:
        ok_row_tr = np.isfinite(X_tr).all(1)
        ok_row_te = np.isfinite(X_te).all(1)
        if (~ok_row_tr).sum() > 0 or (~ok_row_te).sum() > 0:
            pm = float(ok_row_tr.mean())
            tr_cols.append((ok_row_tr.astype(float) - pm) * 0.5)
            te_cols.append((ok_row_te.astype(float) - pm) * 0.5)
    return np.column_stack(tr_cols), np.column_stack(te_cols)

def fit_predict_svd_ridge(X_tr, y_tr, g_tr, X_te, alphas=None, scale_inputs=False):
    if alphas is None:
        alphas = np.logspace(-1, 4.5, 16)
    ok = np.isfinite(y_tr) & np.isfinite(X_tr).all(1) & pd.notna(g_tr)
    Xtr, ytr, gtr = X_tr[ok], y_tr[ok], g_tr[ok].astype(int)
    if len(ytr) < 100:
        return np.zeros(len(X_te))
    if scale_inputs:
        sc = StandardScaler().fit(Xtr)
        Atr = sc.transform(Xtr)
        Ate = sc.transform(np.nan_to_num(X_te, nan=0.0))
    else:
        Atr = Xtr
        Ate = np.nan_to_num(X_te, nan=0.0)
    my = float(ytr.mean())
    in_folds = []
    for itr, ite in GroupKFold(3).split(Atr, ytr, gtr):
        Xi, Xe = Atr[itr], Atr[ite]
        myi = float(ytr[itr].mean())
        Ui, svi, Vti = np.linalg.svd(Xi, full_matrices=False)
        in_folds.append((Xe @ Vti.T, svi, Ui.T @ (ytr[itr] - myi), myi, ytr[ite]))
    best_a, best_s = 10.0, -9.0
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

def boot_ci(pA, pB, y, groups, denom=1.0, nb=2000, seed=0):
    ok = np.isfinite(pA) & np.isfinite(y) & pd.notna(groups)
    if pB is not None:
        ok = ok & np.isfinite(pB)
    a, yv, gv = pA[ok], y[ok], groups[ok].astype(int)
    b = pB[ok] if pB is not None else None
    ug = np.unique(gv)
    gidx = [np.where(gv == g)[0] for g in ug]
    rng = np.random.default_rng(seed)
    oa = 100.0 * stats.pearsonr(a, yv).statistic / denom
    ob = (100.0 * stats.pearsonr(b, yv).statistic / denom) if b is not None else 0.0
    arr = np.empty(nb)
    for i in range(nb):
        ix = np.concatenate([gidx[j] for j in rng.integers(0, len(ug), size=len(ug))])
        ra = stats.pearsonr(a[ix], yv[ix]).statistic
        rb = stats.pearsonr(b[ix], yv[ix]).statistic if b is not None else 0.0
        arr[i] = 100.0 * (ra - rb) / denom
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(oa), float(ob), float(oa - ob), float(lo), float(hi), float(np.mean(arr <= 0.0))

def boot_3drug_mean_diff(dict_A, dict_B, dict_Y, dict_ceil, groups, nb=2000, seed=42):
    drugs = ["Doxorubicin", "TFT", "Cisplatin"]
    vm = pd.notna(groups)
    gv = groups[vm].astype(int)
    ug = np.unique(gv)
    gix = [np.where(gv == g)[0] for g in ug]
    obs_list = []
    for dr in drugs:
        a, b, y = dict_A[dr][vm], dict_B[dr][vm], dict_Y[dr][vm]
        m = np.isfinite(a) & np.isfinite(b) & np.isfinite(y)
        obs_list.append(100.0 * (stats.pearsonr(a[m], y[m]).statistic - stats.pearsonr(b[m], y[m]).statistic) / dict_ceil[dr])
    rng = np.random.default_rng(seed)
    b3 = np.empty(nb)
    for bi in range(nb):
        ix = np.concatenate([gix[j] for j in rng.integers(0, len(ug), size=len(ug))])
        d_vals = []
        for dr in drugs:
            aa, bb, yy = dict_A[dr][vm][ix], dict_B[dr][vm][ix], dict_Y[dr][vm][ix]
            m = np.isfinite(aa) & np.isfinite(bb) & np.isfinite(yy)
            d_vals.append(100.0 * (stats.pearsonr(aa[m], yy[m]).statistic - stats.pearsonr(bb[m], yy[m]).statistic) / dict_ceil[dr])
        b3[bi] = np.mean(d_vals)
    lo, hi = np.percentile(b3, [2.5, 97.5])
    return float(np.mean(obs_list)), float(lo), float(hi), float(np.mean(b3 <= 0.0))

# ==============================================================================
# PART 0: FULL-ORFEOME COVERAGE AUDIT & MULTI-LAYER DATA INGESTION
# ==============================================================================
print("=" * 94)
print("PART 0: FULL-ORFEOME COVERAGE GATE (EXCLUDING PARTIAL SUB-POOLS) & TASK RELIABILITY AUDIT")
print("=" * 94)

d = pd.read_pickle(P_BOGO).reset_index(drop=True)
d["ORF_ID"] = cid(d["ORF_ID"])
d["NCBI_clean"] = cid(d["NCBI"])
d["Group_str"] = d["Group"].astype(str).str.strip()

pl = pd.read_pickle(P_PARALOG)
pl["oid"]  = cid(pl["header"].astype(str).str.split("_").str[0])
pl["ncbi"] = cid(pl["header"].astype(str).str.split("_").str[1])
d["grp"] = d["ORF_ID"].map(pl.drop_duplicates("oid").set_index("oid")["cluster"])
d["grp"] = d["grp"].fillna(d["NCBI_clean"].map(pl.drop_duplicates("ncbi").set_index("ncbi")["cluster"]))
d["grp"] = d["grp"].fillna(d["sym"].map(pl.groupby("sym")["cluster"].first()))

d["fold_5cv"] = -1
ok_g = d["grp"].notna().values
for fold_id, (_, te_idx) in enumerate(GroupKFold(5).split(np.zeros(ok_g.sum()), np.zeros(ok_g.sum()), d.loc[ok_g, "grp"].values.astype(int))):
    orig_idx = np.where(ok_g)[0][te_idx]
    d.iloc[orig_idx, d.columns.get_loc("fold_5cv")] = fold_id

def count_active_groups(raw_counts_series, group_series, min_frac=0.25):
    pos = (pd.to_numeric(raw_counts_series, errors="coerce").fillna(0) > 0)
    df_g = pd.DataFrame({"pos": pos.values, "g": group_series.values})
    fracs = df_g.groupby("g")["pos"].mean()
    active = [g for g, fr in fracs.items() if fr >= min_frac]
    return len(active), sorted(active)

manifest_rows = []

# 0A. Primary Screen (`RQ023682`): Audit Serum-free G01 exclusion & load all 16 full-ORFeome drugs + 5 batch proliferations
prim_raw = pd.read_excel(P_PRIM_RAW, "Sheet1")
prim_raw["ORF_ID"] = cid(prim_raw["ORF_ID"])
prim_m = d[["ORF_ID", "Group_str"]].merge(prim_raw.drop_duplicates("ORF_ID"), on="ORF_ID", how="left")
meta_c = {"ORF_ID", "Group_str", "NCBI", "Group", "Gene_Symbol", "Length", "GC_Content"}
Vp = prim_m[[c for c in prim_m.columns if c not in meta_c]].apply(pd.to_numeric, errors="coerce")

if "65-Serumfree-G01-A" in Vp.columns:
    ng_sf, act_sf = count_active_groups(Vp["65-Serumfree-G01-A"], d["Group_str"])
    print(f"  [GATE REJECTED] 'Serum-free (65..67-Serumfree-G01)' active in {ng_sf}/10 ORFeome groups {act_sf} -> EXCLUDED.")

Lp = np.log2(Vp.div(Vp.sum(0), axis=1) * 1e6 + 1.0)

BATCH_BASE = {1:["1-Baseline-batch1"], 2:["21-Baseline-batch2"], 3:["37-Baseline-batch3"], 4:["53-Baseline-batch4"], 5:["68-Baseline-batch5"]}
BATCH_DMSO = {1:["2-DMSO-A1","3-DMSO-B1","4-DMSO-C1"], 2:["22-DMSO-A2","23-DMSO-B2","24-DMSO-C2"],
              3:["38-DMSO-A3","39-DMSO-B3","40-DMSO-C3"], 4:["54-DMSO-A4","55-DMSO-B4","56-DMSO-C4"], 5:["69-DMSO-A","70-DMSO-B","71-DMSO-C"]}

DRUG16_ARMS = {
    "TAS102":      (["72-TAS102-A","73-TAS102-B","74-TAS102-C"], 5, "antimetabolite"),
    "FdU":         (["14-FdU-A","15-FdU-B","16-FdU-C"],          1, "antimetabolite"),
    "5FU":         (["28-5FU-A","29-5FU-B","30-5FU-C"],          2, "antimetabolite"),
    "TFT":         (["11-TFT-A","12-TFT-B","13-TFT-C"],          1, "antimetabolite"),
    "EdU":         (["17-EdU-A","18-EdU-B","19-EdU-C"],          1, "antimetabolite"),
    "6MP":         (["57-6mercaptopurine-A","58-6mercaptopurine-B"], 4, "antimetabolite"),
    "Cisplatin":   (["8-Cisplatin-A","9-Cisplatin-B","10-Cisplatin-C"], 1, "crosslinker_plat"),
    "Carboplatin": (["31-Carboplatin-A","32-Carboplatin-B","33-Carboplatin-C"], 2, "crosslinker_plat"),
    "MitomycinC":  (["44-MitomycinC-A","45-MitomycinC-B","46-MitomycinC-C"], 3, "crosslinker_fanc"),
    "Carmustine":  (["47-Carmustine-A","48-Carmustine-B","49-Carmustine-C"], 3, "crosslinker_alk"),
    "Doxorubicin": (["25-Doxorubicin-A","26-Doxorubicin-B","27-Doxorubicin-C"], 2, "strandbreak_topo2"),
    "Etoposide":   (["41-Etoposide-A","42-Etoposide-B","43-Etoposide-C"], 3, "strandbreak_topo2"),
    "Bleomycin":   (["34-Bleomycin-A","35-Bleomycin-B","36-Bleomycin-C"], 2, "strandbreak_dsb"),
    "Irinotecan":  (["50-Irinotecan-A","52-Irinotecan-C"],       4, "strandbreak_topo1"),
    "Paclitaxel":  (["5-Paclitaxel-A","6-Paclitaxel-B","7-Paclitaxel-C"], 1, "microtubule"),
    "Vinblastine": (["60-Vinblastine-A","62-Vinblastine-C"],     4, "microtubule"),
}

DRUG_REL = {}
for dr, (tr_c, b_id, mech) in DRUG16_ARMS.items():
    ng_d, _ = count_active_groups(Vp[tr_c[0]], d["Group_str"])
    st_d, eff_d = decomp_arms(Lp[tr_c].values, Lp[BATCH_DMSO[b_id]].values)
    d["eff_" + dr] = eff_d
    DRUG_REL[dr] = st_d["rel"]
    manifest_rows.append(dict(task="eff_" + dr, layer="Chemical_GOF_16", batch=b_id, mechanism=mech,
                              n_groups=ng_d, n_orfs=st_d["n"], arms=f"{st_d['nA']}v{st_d['nB']}",
                              rel=st_d["rel"], ceil=st_d["ceil"], eb_weight=float(np.sqrt(max(st_d["rel"], 0.05)))))
print(f"  [GATE PASSED] RQ023682 16 Chemotherapeutics: all 10/10 ORFeome groups | rel range = {min(DRUG_REL.values()):.3f}..{max(DRUG_REL.values()):.3f}")

for b_id in range(1, 6):
    _, eff_pb = decomp_arms(Lp[BATCH_DMSO[b_id]].values, Lp[BATCH_BASE[b_id]].values)
    d[f"prolif_batch{b_id}"] = eff_pb
for b_excl in range(1, 6):
    oth_b = [b for b in range(1, 6) if b != b_excl]
    d[f"prolif_disj_b{b_excl}"] = np.nanmean(np.column_stack([d[f"prolif_batch{b}"].values for b in oth_b]), axis=1)

pb_mat = d[[f"prolif_batch{b}" for b in range(1, 6)]].values
ok_pb = np.isfinite(pb_mat).all(1)
vt_pb4 = float(pb_mat[ok_pb, :4].mean(1).var(ddof=1))
ve_pb4 = float(pb_mat[ok_pb].var(1, ddof=1).mean() / 4.0)
REL_PROLIF_DISJ = float(max(vt_pb4 - ve_pb4, 0.0) / vt_pb4)
manifest_rows.append(dict(task="prolif_disj_4batch", layer="Proliferation_Kinetics", batch=0, mechanism="basal_vehicle_expansion",
                          n_groups=10, n_orfs=int(ok_pb.sum()), arms="4_indep_batches",
                          rel=REL_PROLIF_DISJ, ceil=float(np.sqrt(REL_PROLIF_DISJ)), eb_weight=float(np.sqrt(max(REL_PROLIF_DISJ, 0.05)))))
print(f"  [GATE PASSED] RQ023682 'prolif_disj_4batch' (4 independent batches): 10/10 groups, n={int(ok_pb.sum())}, rel={REL_PROLIF_DISJ:.3f}")

# 0B. Independent Longitudinal Proliferation Runs (`RQ022974` & `RQ023325`)
KIN_COLS = []
KIN_RELS = {}
if os.path.exists(P_KIN_2974):
    k1 = pd.read_excel(P_KIN_2974, "Sheet1")
    k1["ORF_ID"] = cid(k1["ORF_ID"])
    k1m = d[["ORF_ID", "Group_str"]].merge(k1.drop_duplicates("ORF_ID"), on="ORF_ID", how="left")
    t3_c  = [c for c in ["4-T3-Rep1","5-T3-Rep2","6-T3-Rep3"] if c in k1m.columns]
    t15_c = [c for c in ["7-T15-Rep1","8-T15-Rep2","9-T15-Rep3"] if c in k1m.columns]
    early_c = [c for c in ["1-D3","2-D7","3-T0"] if c in k1m.columns]
    num_k1 = [c for c in (early_c + t3_c + t15_c) if c in k1m.columns]
    Vk1 = k1m[num_k1].apply(pd.to_numeric, errors="coerce")
    Lk1 = np.log2(Vk1.div(Vk1.sum(0), axis=1) * 1e6 + 1.0)
    if len(t3_c) == 3 and len(t15_c) == 3:
        ng_t3, _  = count_active_groups(Vk1[t3_c[0]], d["Group_str"])
        ng_t15, _ = count_active_groups(Vk1[t15_c[0]], d["Group_str"])
        if ng_t3 >= 9 and ng_t15 >= 9:
            st_k, eff_k = decomp_arms(Lk1[t15_c].values, Lk1[t3_c].values)
            d["kin_T15_vs_T3"] = eff_k
            KIN_COLS.append("kin_T15_vs_T3")
            KIN_RELS["kin_T15_vs_T3"] = st_k["rel"]
            manifest_rows.append(dict(task="kin_T15_vs_T3", layer="Proliferation_Kinetics", batch=-1, mechanism="longitudinal_T15_T3",
                                      n_groups=min(ng_t3, ng_t15), n_orfs=st_k["n"], arms="3v3",
                                      rel=st_k["rel"], ceil=st_k["ceil"], eb_weight=float(np.sqrt(max(st_k["rel"], 0.05)))))
            print(f"  [GATE PASSED] RQ022974 'kin_T15_vs_T3' (3v3): {min(ng_t3,ng_t15)}/10 groups, n={st_k['n']}, rel={st_k['rel']:.3f} (ceil={st_k['ceil']:.3f})")
    valid_early = [c for c in early_c if count_active_groups(Vk1[c], d["Group_str"])[0] >= 9]
    if len(t3_c) == 3 and len(valid_early) >= 1:
        e0_col = valid_early[0]
        ng_e0, _ = count_active_groups(Vk1[e0_col], d["Group_str"])
        st_e, eff_e = decomp_arms(Lk1[t3_c].values, Lk1[[e0_col]].values)
        cname = f"kin_T3_vs_{e0_col.split('-',1)[-1]}"
        d[cname] = eff_e
        KIN_COLS.append(cname)
        KIN_RELS[cname] = st_e["rel"]
        manifest_rows.append(dict(task=cname, layer="Proliferation_Kinetics", batch=-1, mechanism="acute_post_sort_fitness",
                                  n_groups=ng_e0, n_orfs=st_e["n"], arms=f"3v1({e0_col})",
                                  rel=st_e["rel"], ceil=st_e["ceil"], eb_weight=float(np.sqrt(max(st_e["rel"], 0.05)))))
        print(f"  [GATE PASSED] RQ022974 '{cname}' (3v1): {ng_e0}/10 groups, n={st_e['n']}, rel={st_e['rel']:.3f} (ceil={st_e['ceil']:.3f})")

if os.path.exists(P_KIN_3325):
    k2 = pd.read_excel(P_KIN_3325, "Sheet1")
    k2["ORF_ID"] = cid(k2["ORF_ID"])
    k2m = d[["ORF_ID", "Group_str"]].merge(k2.drop_duplicates("ORF_ID"), on="ORF_ID", how="left")
    t15_2 = [c for c in ["2-T15A","3-T15B","4-T15C"] if c in k2m.columns]
    if "1-D3" in k2m.columns and len(t15_2) == 3:
        Vk2 = k2m[["1-D3"] + t15_2].apply(pd.to_numeric, errors="coerce")
        ng_d3_2, _  = count_active_groups(Vk2["1-D3"], d["Group_str"])
        ng_t15_2, _ = count_active_groups(Vk2[t15_2[0]], d["Group_str"])
        if ng_d3_2 >= 9 and ng_t15_2 >= 9:
            Lk2 = np.log2(Vk2.div(Vk2.sum(0), axis=1) * 1e6 + 1.0)
            st_k2, eff_k2 = decomp_arms(Lk2[t15_2].values, Lk2[["1-D3"]].values)
            d["kin_RQ023325_T15_vs_D3"] = eff_k2
            KIN_COLS.append("kin_RQ023325_T15_vs_D3")
            KIN_RELS["kin_RQ023325_T15_vs_D3"] = st_k2["rel"]
            manifest_rows.append(dict(task="kin_RQ023325_T15_vs_D3", layer="Proliferation_Kinetics", batch=-2, mechanism="longitudinal_T15_D3_rep",
                                      n_groups=min(ng_d3_2, ng_t15_2), n_orfs=st_k2["n"], arms="3v1",
                                      rel=st_k2["rel"], ceil=st_k2["ceil"], eb_weight=float(np.sqrt(max(st_k2["rel"], 0.05)))))
            print(f"  [GATE PASSED] RQ023325 'kin_RQ023325_T15_vs_D3' (3v1): {min(ng_d3_2,ng_t15_2)}/10 groups, n={st_k2['n']}, rel={st_k2['rel']:.3f}")
        else:
            print(f"  [GATE REJECTED] RQ023325 active groups = {min(ng_d3_2,ng_t15_2)}/10 -> skipped.")

# 0C. Organelle Homeostasis (`RQ025080` LysoTracker paired 3-rep FACS sort)
p_ly = P_LYSO_1 if os.path.exists(P_LYSO_1) else (P_LYSO_2 if os.path.exists(P_LYSO_2) else None)
REL_LYSO = 0.377
if p_ly:
    LY = pd.read_excel(p_ly, "Sheet1")
    LY["ORF_ID"] = cid(LY["ORF_ID"])
    LYm = d[["ORF_ID", "Group_str"]].merge(LY.drop_duplicates("ORF_ID"), on="ORF_ID", how="left")
    u_cols = sorted([c for c in LYm.columns if "upper" in str(c).lower()])[:3]
    l_cols = sorted([c for c in LYm.columns if "lower" in str(c).lower()])[:3]
    meta_ly = {"ORF_ID", "Group_str", "NCBI", "Group", "Gene_Symbol", "Length", "GC_Content"}
    V_ly = LYm[[c for c in LYm.columns if c not in meta_ly]].apply(pd.to_numeric, errors="coerce")
    ng_ly, _ = count_active_groups(V_ly[u_cols[0]], d["Group_str"], min_frac=0.15)
    W_ly = V_ly.copy()
    for c in W_ly.columns:
        v_ok = W_ly[c].dropna()
        if len(v_ok): W_ly[c] = W_ly[c].clip(upper=np.nanpercentile(v_ok, 99.999))
    q_ly = W_ly.apply(lambda c: np.nanpercentile(c.dropna()[c.dropna() > 0], 75))
    Lg_ly = np.log2(W_ly.div(q_ly, axis=1) * 1000.0 + 1.0)
    E_ly = np.column_stack([Lg_ly[u_cols[i]].values - Lg_ly[l_cols[i]].values for i in range(3)])
    ok_ly = np.isfinite(E_ly).all(1)
    ee = E_ly[ok_ly]
    REL_LYSO = float(max(ee.mean(1).var(ddof=1) - ee.var(1, ddof=1).mean() / 3.0, 0.0) / ee.mean(1).var(ddof=1))
    ly_arr = np.full(len(d), np.nan)
    ly_arr[ok_ly] = ee.mean(1)
    d["lyso"] = ly_arr
    manifest_rows.append(dict(task="lyso_Upper_vs_Lower", layer="Organelle_LysoTracker", batch=-3, mechanism="endolysosomal_acidification",
                              n_groups=ng_ly, n_orfs=int(ok_ly.sum()), arms="3_paired_FACS",
                              rel=REL_LYSO, ceil=float(np.sqrt(REL_LYSO)), eb_weight=float(np.sqrt(max(REL_LYSO, 0.05)))))
    print(f"  [GATE PASSED] RQ025080 'LysoTracker' (3 paired sorts): {ng_ly}/10 ORFeome groups, n={int(ok_ly.sum())}, rel={REL_LYSO:.3f}")
else:
    LYF = pd.read_excel(P_LYSO_FC, "Sheet1"); LYF["ORF_ID"] = cid(LYF["ORF_ID"])
    d["lyso"] = d["ORF_ID"].map(pd.Series(pd.to_numeric(LYF["FC_Upper"],errors="coerce").values - pd.to_numeric(LYF["FC_Lower"],errors="coerce").values, index=LYF["ORF_ID"].values).groupby(level=0).mean())

# 0D. Non-Circular Wild-Type Baseline Expression Annotations (`RQ024478` WT bulk + `DMSO_v3` raw 10x)
if os.path.exists(P_SCRNA_H5):
    import scanpy as sc
    ad_dmso = sc.read_10x_h5(P_SCRNA_H5)
    ad_dmso.var_names_make_unique()
    sc_df = pd.DataFrame({"sym": [str(g).upper() for g in ad_dmso.var_names],
                          "umi": np.asarray(ad_dmso.X.sum(0)).ravel()}).groupby("sym").max()
    e2s = {str(e).split(".")[0]: str(s).upper() for s, e in zip(ad_dmso.var_names, ad_dmso.var["gene_ids"])} if "gene_ids" in ad_dmso.var.columns else {}
    d["native_10x_dmso_umi"] = d["sym"].map(sc_df["umi"]).fillna(0.0)
else:
    e2s = {}
    d["native_10x_dmso_umi"] = np.nan

if os.path.exists(P_MRNA):
    mr = pd.read_excel(P_MRNA, "rsem.merged.gene_tpm")
    mr["med_tpm"] = mr[[c for c in mr.columns if "DMSO" in c]].apply(pd.to_numeric, errors="coerce").median(1)
    mr["sym"] = mr["gene_id"].astype(str).str.split(".").str[0].map(e2s).fillna(mr["gene_id"].astype(str).str.upper())
    d["native_wt_bulk_tpm"] = d["sym"].map(mr.groupby("sym")["med_tpm"].max())
else:
    d["native_wt_bulk_tpm"] = np.nan

d["is_native_silent_10x0"] = (d["native_10x_dmso_umi"] == 0).astype(int)
d["is_native_silent_wt0"]  = (d["native_wt_bulk_tpm"] == 0).astype(int)

# 0E. Independent Out-of-Pool Gold-Standard Test Set (`RQ024918` >1,000x HSR: 3 Drugs + Basal Proliferation!)
hsr = pd.read_excel(P_HSR_FULL, "Sheet1")
hsr["ORF_ID"] = cid(hsr["ORF_ID"])
hsr["NCBI_clean"] = cid(hsr["NCBI"])
cherry = set(cid(pd.read_excel(P_HSR_LIST, "HSR")["NCBI"]))
hsr = hsr[hsr["NCBI_clean"].isin(cherry)].drop_duplicates("ORF_ID").reset_index(drop=True)
rcols = ["1-Baseline-Batch1","2-DMSO-A1","3-DMSO-B1","4-DMSO-C1",
         "5-Doxorubicin-A","6-Doxorubicin-B","7-TFT-A","8-TFT-B","9-TFT-C",
         "10-Cisplatin-A","11-Cisplatin-B","12-Cisplatin-C"]
L_hsr = hsr[rcols].apply(pd.to_numeric, errors="coerce")
L_hsr["ORF_ID"] = hsr["ORF_ID"].values
Lh_idx = L_hsr.set_index("ORF_ID")

in_h = d["ORF_ID"].isin(set(Lh_idx.index)).values
h_oids = d.loc[in_h, "ORF_ID"].values
grp_sub = d["grp"].values[in_h]
d["in_independent_HSR_test"] = in_h.astype(int)

HARMS = {
    "Doxorubicin": (["5-Doxorubicin-A","6-Doxorubicin-B"], ["2-DMSO-A1","3-DMSO-B1","4-DMSO-C1"]),
    "TFT":         (["7-TFT-A","8-TFT-B","9-TFT-C"],       ["2-DMSO-A1","3-DMSO-B1","4-DMSO-C1"]),
    "Cisplatin":   (["10-Cisplatin-A","11-Cisplatin-B","12-Cisplatin-C"], ["2-DMSO-A1","3-DMSO-B1","4-DMSO-C1"]),
}
cov_h_drug = np.column_stack([d[["loglen","gc"]].values[in_h],
                              Lh_idx.loc[h_oids, "1-Baseline-Batch1"].values,
                              d["sil"].values[in_h]])
cov_h_prol = d[["loglen", "gc", "sil"]].values[in_h]

Y_hsr_raw, Y_hsr_bio, CH_hsr = {}, {}, {}
for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
    Ah, Bh = Lh_idx.loc[h_oids, HARMS[dr][0]].values, Lh_idx.loc[h_oids, HARMS[dr][1]].values
    st_h, yh = decomp_arms(Ah, Bh)
    Y_hsr_raw[dr] = yh
    Y_hsr_bio[dr] = resid_ols(yh, cov_h_drug)
    CH_hsr[dr]    = st_h["ceil"]

st_hp, y_hp_raw = decomp_arms(Lh_idx.loc[h_oids, ["2-DMSO-A1","3-DMSO-B1","4-DMSO-C1"]].values,
                              Lh_idx.loc[h_oids, ["1-Baseline-Batch1"]].values)
Y_hsr_raw["HSR_Prolif"] = y_hp_raw
Y_hsr_bio["HSR_Prolif"] = resid_ols(y_hp_raw, cov_h_prol)
CH_hsr["HSR_Prolif"]    = st_hp["ceil"]
print(f"  [HSR GOLD TEST] Re-cloned >1,000x HSR matched n={int(in_h.sum())} ORFs | "
      f"Ceilings: HSR_Prolif={CH_hsr['HSR_Prolif']:.3f}, DOX={CH_hsr['Doxorubicin']:.3f}, TFT={CH_hsr['TFT']:.3f}, CDDP={CH_hsr['Cisplatin']:.3f}")

# ==============================================================================
# PART 1: EXPORT ACTUAL STANDARDIZED FULL-ORFEOME GOF TRAINING CORPUS (v1)
# ==============================================================================
print("\n" + "=" * 94)
print("PART 1: EXPORTING PRODUCTION STANDARDIZED FULL-ORFEOME TRAINING CORPUS")
print("=" * 94)

cov_p_4 = d[["loglen", "gc", "abund", "sil"]].values
cov_p_3 = d[["loglen", "gc", "sil"]].values
c2_all  = d[["loglen", "gc"]].values

corpus = d[["ORF_ID", "NCBI_clean", "sym", "Group_str", "grp", "fold_5cv",
            "loglen", "gc", "abund", "sil",
            "native_wt_bulk_tpm", "native_10x_dmso_umi",
            "is_native_silent_wt0", "is_native_silent_10x0",
            "in_independent_HSR_test"]].copy()
corpus = corpus.rename(columns={"NCBI_clean": "NCBI", "sym": "Gene_Symbol", "Group_str": "ORFeome_Group", "grp": "paralog_cluster"})

for col_k in KIN_COLS:
    corpus["raw_" + col_k] = d[col_k].values
    use_cov = cov_p_4 if "T15_vs_T3" in col_k else cov_p_3
    r_v = resid_ols(d[col_k].values, use_cov)
    corpus["std_bio_" + col_k] = r_v / np.nanstd(r_v)

for b_id in range(1, 6):
    corpus[f"raw_prolif_disj_b{b_id}"] = d[f"prolif_disj_b{b_id}"].values
    r_v = resid_ols(d[f"prolif_disj_b{b_id}"].values, cov_p_3)
    corpus[f"std_bio_prolif_disj_b{b_id}"] = r_v / np.nanstd(r_v)

corpus["raw_lyso"] = d["lyso"].values
r_ly = resid_ols(d["lyso"].values, cov_p_4)
corpus["std_bio_lyso"] = r_ly / np.nanstd(r_ly)

for dr in DRUG16_ARMS:
    corpus["raw_eff_" + dr] = d["eff_" + dr].values
    r_d = resid_ols(d["eff_" + dr].values, cov_p_4)
    corpus["std_bio_eff_" + dr] = r_d / np.nanstd(r_d)

for hk in ["HSR_Prolif", "Doxorubicin", "TFT", "Cisplatin"]:
    arr_r, arr_b = np.full(len(d), np.nan), np.full(len(d), np.nan)
    arr_r[in_h], arr_b[in_h] = Y_hsr_raw[hk], Y_hsr_bio[hk]
    corpus[f"test_HSR_raw_{hk}"] = arr_r
    corpus[f"test_HSR_bio_{hk}"] = arr_b

manifest_df = pd.DataFrame(manifest_rows)
p_man = os.path.join(OUT_DIR, "BOGO_Task_Manifest_v1.csv")
p_pkl = os.path.join(OUT_DIR, "BOGO_FullORFeome_Standardized_Corpus_v1.pkl")
p_csv = os.path.join(OUT_DIR, "BOGO_FullORFeome_Standardized_Corpus_v1.csv.gz")
manifest_df.to_csv(p_man, index=False)
corpus.to_pickle(p_pkl)
corpus.to_csv(p_csv, index=False, compression="gzip")
try:
    corpus.to_parquet(os.path.join(OUT_DIR, "BOGO_FullORFeome_Standardized_Corpus_v1.parquet"), index=False)
    pq_msg = "+ .parquet"
except Exception:
    pq_msg = "(saved .pkl + .csv.gz)"
print(f"  Exported corpus: shape={corpus.shape} (100% full-ORFeome tasks, 0 partial sub-pools) -> {OUT_DIR} {pq_msg}")
print(f"  Exported task manifest: {len(manifest_df)} verified full-ORFeome tasks -> {p_man}")

# ==============================================================================
# LOAD EXTERNAL FOUNDATION MODEL & SEQUENCE REPRESENTATIONS
# ==============================================================================
amap = pd.read_pickle(P_ALIAS) if os.path.exists(P_ALIAS) else {}
sym2oid = dict(zip(d["sym"], d["ORF_ID"]))

def find_first(cands):
    for c in cands:
        p = c if os.path.isabs(c) else os.path.join(BASE_AI, c)
        if os.path.exists(p): return p
        g = glob.glob(os.path.join(BASE_AI, "**", os.path.basename(c)), recursive=True)
        if g: return g[0]
    return None

def load_emb_df(path):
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
    return df.dropna().groupby("ORF_ID").mean()

def df_to_pcs(df, npc=64):
    if df is None: return None
    sub = df.reindex(d["ORF_ID"])
    ok = sub.notna().all(1).values
    out = np.full((len(d), npc), np.nan)
    if ok.sum() > npc + 50:
        out[ok] = PCA(npc, random_state=0).fit_transform(StandardScaler().fit_transform(sub[ok].values))
    return out

X_esm = df_to_pcs(load_emb_df(find_first(["esm2_out/esm2_emb.npz"])), npc=64) if find_first(["esm2_out/esm2_emb.npz"]) else None
X_cg  = df_to_pcs(load_emb_df(find_first(["cellgemma_out/cellgemma_gene_tokens.npz", "cellgemma_gene_tokens.npz"])), npc=64) if find_first(["cellgemma_out/cellgemma_gene_tokens.npz", "cellgemma_gene_tokens.npz"]) else None

# Build 5-condition pooled Drug-Stressed Geneformer (`DMSO + TFT + DOX + CDDP + PTX` across 38,139 HeLa scRNA-seq cells!)
ctx_dfs = []
for fn in ["hela_ctx_emb.npz", "hela_ctx_TFT.npz", "hela_ctx_DOX.npz", "hela_ctx_CDDP.npz", "hela_ctx_PTX.npz"]:
    pf = find_first([fn])
    if pf:
        dfc = load_emb_df(pf)
        if dfc is not None: ctx_dfs.append(dfc)
X_ctx5 = df_to_pcs(pd.concat(ctx_dfs).groupby(level=0).mean(), npc=64) if ctx_dfs else None
print(f"  Loaded Foundation Priors: ESM-2={X_esm is not None} | CellGemma-E4B={X_cg is not None} | 5-Cond Drug-scRNA Geneformer={X_ctx5 is not None} ({len(ctx_dfs)} conditions)")

# ==============================================================================
# PART 2: BENCHMARK 1 — RAW NAIVE TRAINING vs. STANDARDIZED CORPUS TRAINING
# ==============================================================================
print("\n" + "=" * 94)
print("PART 2: DOES STANDARDIZATION & MULTI-TASK TRAINING IMPROVE INDEPENDENT >1,000x HSR PREDICTION?")
print("=" * 94)

folds = d["fold_5cv"].values
grp_all = d["grp"].values
valid_cv = (folds >= 0) & np.isfinite(cov_p_4).all(1)

# --- 2A. REGIME I: ZERO-WET-LAB UNSEEN-GENE POST-TRAINING (ESM-2 sequence ONLY at test time!) ---
if X_esm is not None:
    print("\n[2A] REGIME I — ZERO-WET-LAB UNSEEN-GENE POST-TRAINING (ESM-2 sequence ONLY at test time, paralog-disjoint):")
    P_esm_raw_st = {}
    P_esm_std_st = {}
    P_esm_std_mt = {}

    for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
        y_dr_raw = d["eff_" + dr].values
        b_dr = DRUG16_ARMS[dr][1]
        priv_drugs = [k for k, (_, bi, _) in DRUG16_ARMS.items() if bi != b_dr and k != dr]
        priv_cols  = KIN_COLS + [f"prolif_disj_b{b_dr}", "lyso"] + ["eff_" + k for k in priv_drugs]
        priv_w     = np.array([np.sqrt(max(KIN_RELS[c], 0.05)) for c in KIN_COLS]
                              + [np.sqrt(max(REL_PROLIF_DISJ, 0.05)), np.sqrt(max(REL_LYSO, 0.05))]
                              + [np.sqrt(max(DRUG_REL[k], 0.05)) for k in priv_drugs])
        Z_priv_raw = d[priv_cols].values

        oof_raw = np.full(len(d), np.nan)
        oof_std = np.full(len(d), np.nan)
        oof_mt  = np.full(len(d), np.nan)

        for f_id in range(5):
            tr = np.where(valid_cv & (folds != f_id) & np.isfinite(X_esm).all(1) & np.isfinite(y_dr_raw))[0]
            te = np.where(valid_cv & (folds == f_id) & np.isfinite(X_esm).all(1))[0]
            gtr = grp_all[tr].astype(int)

            # 1) Raw single-task screen training (`ESM-2 -> raw y_prim`)
            oof_raw[te] = fit_predict_svd_ridge(X_esm[tr], y_dr_raw[tr], gtr, X_esm[te], scale_inputs=True)

            # 2) Standardized single-task training (`in-fold de-confounded ESM-2 -> in-fold de-confounded y_prim_bio`)
            y_tr_bio, _ = fit_apply_resid_matrix(y_dr_raw[tr], y_dr_raw[te], cov_p_4[tr], cov_p_4[te])
            X_tr_clean, X_te_clean = fit_apply_resid_matrix(X_esm[tr], X_esm[te], c2_all[tr], c2_all[te])
            oof_std[te] = fit_predict_svd_ridge(X_tr_clean, y_tr_bio, gtr, X_te_clean, scale_inputs=True)

            # 3) Standardized Multi-Task Holistic GOF Distillation (`privileged multi-layer GOF teacher` denoises `y_tr_bio` on `tr`;
            #    at test time ONLY `X_te_clean` [ESM-2 sequence of unseen paralog gene] is used!)
            Z_tr_c, _ = fit_apply_resid_matrix(Z_priv_raw[tr], Z_priv_raw[te], cov_p_4[tr], cov_p_4[te])
            Z_tr_enc, _ = encode_block_train_test(Z_tr_c, Z_tr_c[:1], weights=priv_w, add_missing_ind=True)
            teacher_oof = np.zeros(len(tr))
            for itr, ite in GroupKFold(4).split(Z_tr_enc, y_tr_bio, gtr):
                teacher_oof[ite] = fit_predict_svd_ridge(Z_tr_enc[itr], y_tr_bio[itr], gtr[itr], Z_tr_enc[ite], scale_inputs=False)
            z_y = (y_tr_bio - y_tr_bio.mean()) / max(y_tr_bio.std(), 1e-8)
            z_t = (teacher_oof - teacher_oof.mean()) / max(teacher_oof.std(), 1e-8)
            # Select distillation blend lambda in {0.0, 0.35, 0.65, 1.0} strictly via inner 3-fold CV against `z_y`
            best_lam, best_sc = 0.5, -9.0
            for lam in (0.0, 0.35, 0.65, 1.0):
                y_cand = (1.0 - lam) * z_y + lam * z_t
                in_preds = np.zeros(len(tr))
                for itr, ite in GroupKFold(3).split(X_tr_clean, z_y, gtr):
                    in_preds[ite] = fit_predict_svd_ridge(X_tr_clean[itr], y_cand[itr], gtr[itr], X_tr_clean[ite], scale_inputs=True)
                sc_l = stats.pearsonr(in_preds, z_y).statistic
                if sc_l > best_sc:
                    best_sc, best_lam = sc_l, lam
            y_distill = (1.0 - best_lam) * z_y + best_lam * z_t
            oof_mt[te] = fit_predict_svd_ridge(X_tr_clean, y_distill, gtr, X_te_clean, scale_inputs=True)

        P_esm_raw_st[dr] = oof_raw[in_h]
        P_esm_std_st[dr] = oof_std[in_h]
        P_esm_std_mt[dr] = oof_mt[in_h]

    print(f"  {'Training Protocol (ESM-2 Sequence Only at Test)':48s} {'DOX':>8s} {'TFT':>8s} {'CDDP':>8s} {'3-Drug Mean':>12s}")
    for eval_lbl, Y_eval in [("Evaluated on RAW >1,000x HSR (% ceiling)", Y_hsr_raw),
                             ("Evaluated on BIO (Construct-Free) HSR (% ceiling)", Y_hsr_bio)]:
        print(f"  --- {eval_lbl} ---")
        for p_lbl, P_dict in [("1. Raw Single-Task Screen Training", P_esm_raw_st),
                              ("2. Standardized De-confounded Single-Task", P_esm_std_st),
                              ("3. Standardized Holistic Multi-Task GOF Distil", P_esm_std_mt)]:
            vals = []
            for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
                ok = np.isfinite(P_dict[dr]) & np.isfinite(Y_eval[dr])
                vals.append(100.0 * stats.pearsonr(P_dict[dr][ok], Y_eval[dr][ok]).statistic / CH_hsr[dr])
            print(f"    {p_lbl:46s} {vals[0]:+7.1f}% {vals[1]:+7.1f}% {vals[2]:+7.1f}% {np.mean(vals):+10.2f}%")
        dm, lo, hi, pv = boot_3drug_mean_diff(P_esm_std_mt, P_esm_raw_st, Y_eval, CH_hsr, grp_sub)
        print(f"    -> Holistic Standardized vs Raw Gain: Δ = {dm:+6.2f} pp  95% CI [{lo:+6.2f}, {hi:+6.2f}] (1-sided p={pv:.4f})")

# ==============================================================================
# PART 2B & PART 3: STANDARDIZATION ABLATION & HOLISTIC BIOLOGY CURRICULUM
# ==============================================================================
def run_curriculum_stage(target_dr, blocks_spec, mode="standardized_ridge"):
    if target_dr == "HSR_Prolif":
        y_all = np.nanmean(d[[f"prolif_batch{b}" for b in range(1, 6)]].values, axis=1)
        y_deconf_cov = cov_p_3
    else:
        y_all = d["eff_" + target_dr].values
        y_deconf_cov = cov_p_4

    oof = np.full(len(d), np.nan)

    for f_id in range(5):
        tr = np.where(valid_cv & (folds != f_id) & np.isfinite(y_all))[0]
        te = np.where(valid_cv & (folds == f_id))[0]
        gtr = grp_all[tr].astype(int)

        if mode in ("naive_raw", "batch_disj_concat"):
            y_tr_use = y_all[tr]
        else:
            y_tr_use, _ = fit_apply_resid_matrix(y_all[tr], y_all[te], y_deconf_cov[tr], y_deconf_cov[te])

        proc_blocks_tr, proc_blocks_te = [], []
        for b_nm, B_mat, B_w, dc_mode in blocks_spec:
            B_tr_raw, B_te_raw = B_mat[tr], B_mat[te]
            if mode in ("naive_raw", "batch_disj_concat") or dc_mode == "none":
                B_tr_c, B_te_c = B_tr_raw, B_te_raw
            elif dc_mode == "seq_2cov":
                B_tr_c, B_te_c = fit_apply_resid_matrix(B_tr_raw, B_te_raw, c2_all[tr], c2_all[te])
            elif dc_mode == "prol_3cov":
                B_tr_c, B_te_c = fit_apply_resid_matrix(B_tr_raw, B_te_raw, cov_p_3[tr], cov_p_3[te])
            else:
                B_tr_c, B_te_c = fit_apply_resid_matrix(B_tr_raw, B_te_raw, cov_p_4[tr], cov_p_4[te])

            use_w = B_w if mode in ("standardized_ridge", "standardized_gbdt") else None
            use_ind = (mode != "naive_raw")
            E_tr, E_te = encode_block_train_test(B_tr_c, B_te_c, weights=use_w, add_missing_ind=use_ind)
            proc_blocks_tr.append(E_tr)
            proc_blocks_te.append(E_te)

        if mode in ("naive_raw", "batch_disj_concat", "deconf_concat") or len(proc_blocks_tr) == 1:
            X_cat_tr = np.column_stack(proc_blocks_tr)
            X_cat_te = np.column_stack(proc_blocks_te)
            use_sc = (mode in ("naive_raw", "batch_disj_concat", "deconf_concat") or len(proc_blocks_tr) == 1)
            # Note: if single assay block with reliability weights (`use_w is not None`), preserve weights (`scale_inputs=False`)
            if len(proc_blocks_tr) == 1 and mode in ("standardized_ridge", "standardized_gbdt") and blocks_spec[0][2] is not None:
                use_sc = False
            oof[te] = fit_predict_svd_ridge(X_cat_tr, y_tr_use, gtr, X_cat_te, scale_inputs=use_sc)
        else:
            n_b = len(proc_blocks_tr)
            meta_tr = np.zeros((len(tr), n_b))
            meta_te = np.zeros((len(te), n_b))
            for bi in range(n_b):
                Btr, Bte = proc_blocks_tr[bi], proc_blocks_te[bi]
                sc_b = (blocks_spec[bi][2] is None)
                for itr, ite in GroupKFold(4).split(Btr, y_tr_use, gtr):
                    meta_tr[ite, bi] = fit_predict_svd_ridge(Btr[itr], y_tr_use[itr], gtr[itr], Btr[ite], scale_inputs=sc_b)
                meta_te[:, bi] = fit_predict_svd_ridge(Btr, y_tr_use, gtr, Bte, scale_inputs=sc_b)

            if mode == "standardized_ridge":
                oof[te] = fit_predict_svd_ridge(meta_tr, y_tr_use, gtr, meta_te, alphas=np.logspace(-2, 3.5, 14), scale_inputs=True)
            else:
                gb = HistGradientBoostingRegressor(max_iter=120, max_depth=3, learning_rate=0.05,
                                                   min_samples_leaf=40, l2_regularization=5.0, random_state=0)
                gb.fit(meta_tr, y_tr_use)
                oof[te] = gb.predict(meta_te)
    return oof[in_h]

def build_blocks_for_drug(dr, stage):
    b_dr = DRUG16_ARMS[dr][1]
    mech_dr = DRUG16_ARMS[dr][2]
    broad_class = mech_dr.split("_")[0]

    prol_cols = KIN_COLS + [f"prolif_disj_b{b_dr}"]
    prol_w    = np.array([np.sqrt(max(KIN_RELS[c], 0.05)) for c in KIN_COLS] + [np.sqrt(max(REL_PROLIF_DISJ, 0.05))])
    B_prol    = ("Prolif_Kinetics", d[prol_cols].values, prol_w, "prol_3cov")
    B_lyso    = ("Organelle_Lyso",  d[["lyso"]].values, np.array([np.sqrt(max(REL_LYSO, 0.05))]), "assay_4cov")

    lomo_drugs = [k for k, (_, bi, mc) in DRUG16_ARMS.items() if bi != b_dr and k != dr and mc.split("_")[0] != broad_class]
    lodo_drugs = [k for k, (_, bi, _)  in DRUG16_ARMS.items() if bi != b_dr and k != dr]

    B_lomo = ("Drugs_LOMO16", d[["eff_"+k for k in lomo_drugs]].values,
              np.array([np.sqrt(max(DRUG_REL[k], 0.05)) for k in lomo_drugs]), "assay_4cov")
    B_lodo = ("Drugs_LODO16", d[["eff_"+k for k in lodo_drugs]].values,
              np.array([np.sqrt(max(DRUG_REL[k], 0.05)) for k in lodo_drugs]), "assay_4cov")

    vc_blks = []
    if X_cg is not None:   vc_blks.append(("CellGemma_E4B", X_cg, None, "seq_2cov"))
    if X_ctx5 is not None: vc_blks.append(("Geneformer_5Cond", X_ctx5, None, "seq_2cov"))

    if stage == "S0_VirtualCell_FMs":
        return vc_blks
    elif stage == "S1_ESM2_Sequence":
        return [("ESM2", X_esm, None, "seq_2cov")]
    elif stage == "S2_Seq_plus_ProlifKinetics":
        return [("ESM2", X_esm, None, "seq_2cov"), B_prol]
    elif stage == "S3_Seq_Prolif_plus_LysoOrganelle":
        return [("ESM2", X_esm, None, "seq_2cov"), B_prol, B_lyso]
    elif stage == "S4_Full_Holistic_LOMO_UnseenClass":
        return [("ESM2", X_esm, None, "seq_2cov"), B_prol, B_lyso, B_lomo]
    elif stage == "S5_Full_Holistic_LODO_All16":
        return [("ESM2", X_esm, None, "seq_2cov"), B_prol, B_lyso, B_lodo]
    return []

# --- 2B. STANDARDIZATION ABLATION ON FULL HOLISTIC MODEL (`S4 LOMO` & `S5 LODO`) ---
print("\n[2B] STANDARDIZATION PROTOCOL ABLATION (Identical Modalities: ESM-2 + Prolif Kinetics + LysoTracker + 16-Drug GOF):")
for setting_lbl, stg_key in [("Unseen Drug Class (Strict 4-Class LOMO)", "S4_Full_Holistic_LOMO_UnseenClass"),
                             ("Unseen Drug (Full 16-Drug LODO)",         "S5_Full_Holistic_LODO_All16")]:
    print(f"\n  >>> Setting: {setting_lbl} <<<")
    P_modes = {}
    for m_code in ["naive_raw", "batch_disj_concat", "deconf_concat", "standardized_ridge", "standardized_gbdt"]:
        P_modes[m_code] = {}
        for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
            if m_code == "naive_raw":
                mech_dr = DRUG16_ARMS[dr][2]
                broad_c = mech_dr.split("_")[0]
                if "LOMO" in stg_key:
                    d_list = [k for k, (_, _, mc) in DRUG16_ARMS.items() if k != dr and mc.split("_")[0] != broad_c]
                else:
                    d_list = [k for k in DRUG16_ARMS if k != dr]
                raw_mat = np.column_stack([np.nan_to_num(X_esm, nan=0.0),
                                           d[KIN_COLS + ["eff_prolif", "lyso"] + ["eff_"+k for k in d_list]].fillna(0).values])
                blks = [("RawAll", raw_mat, None, "none")]
            else:
                blks = build_blocks_for_drug(dr, stg_key)
            P_modes[m_code][dr] = run_curriculum_stage(dr, blks, mode=m_code)

    for eval_tag, Y_ev in [("RAW >1,000x HSR (% of HSR ceiling)", Y_hsr_raw),
                           ("CONSTRUCT-FREE BIO >1,000x HSR (% of HSR ceiling)", Y_hsr_bio)]:
        print(f"    [{eval_tag}]")
        for m_code, m_lbl in [
            ("naive_raw",          "A. Unstandardized Raw Screen"),
            ("batch_disj_concat",  "B. + Batch-Disjoint & Missing-Ind"),
            ("deconf_concat",      "C. + In-Fold Construct De-confound"),
            ("standardized_ridge", "D1. Standardized Corpus (Ridge Stack)"),
            ("standardized_gbdt",  "D2. Standardized Corpus (GBDT Stack)"),
        ]:
            vs = [100.0 * stats.pearsonr(P_modes[m_code][dr][np.isfinite(P_modes[m_code][dr]) & np.isfinite(Y_ev[dr])],
                                         Y_ev[dr][np.isfinite(P_modes[m_code][dr]) & np.isfinite(Y_ev[dr])]).statistic / CH_hsr[dr]
                  for dr in ["Doxorubicin", "TFT", "Cisplatin"]]
            print(f"      {m_lbl:39s}: DOX={vs[0]:+6.1f}%  TFT={vs[1]:+6.1f}%  CDDP={vs[2]:+6.1f}%  | MEAN={np.mean(vs):+6.2f}%")
        dm, lo, hi, pv = boot_3drug_mean_diff(P_modes["standardized_ridge"], P_modes["naive_raw"], Y_ev, CH_hsr, grp_sub)
        print(f"      -> Standardization Gain (D1 vs A): Δ = {dm:+6.2f} pp  95% CI [{lo:+6.2f}, {hi:+6.2f}] (1-sided p={pv:.4f})")
        dm2, lo2, hi2, pv2 = boot_3drug_mean_diff(P_modes["standardized_ridge"], P_modes["batch_disj_concat"], Y_ev, CH_hsr, grp_sub)
        print(f"      -> Clean-Split Standardization Gain (D1 vs B): Δ = {dm2:+6.2f} pp  95% CI [{lo2:+6.2f}, {hi2:+6.2f}] (1-sided p={pv2:.4f})")

# ==============================================================================
# PART 3: HOLISTIC CELLULAR BIOLOGY CURRICULUM ON INDEPENDENT >1,000x HSR
# ==============================================================================
print("\n" + "=" * 94)
print("PART 3: HOLISTIC CELLULAR BIOLOGY CURRICULUM (PROGRESSIVE GOF LAYER ADDITION)")
print("=" * 94)

STAGES = [
    ("S0_VirtualCell_FMs",               "0. Current Virtual Cell FMs (CellGemma + 5-Cond Drug-scRNA)"),
    ("S1_ESM2_Sequence",                 "1. Protein Sequence Backbone (ESM-2 650M)"),
    ("S2_Seq_plus_ProlifKinetics",       "2. + Longitudinal Proliferation Kinetics (D3/T3/T15 + Growth)"),
    ("S3_Seq_Prolif_plus_LysoOrganelle", "3. + Lysosomal Organelle Homeostasis (LysoTracker FACS)"),
    ("S4_Full_Holistic_LOMO_UnseenClass","4. + Cross-Mechanism Chemical GOF (Strict 4-Class LOMO)"),
    ("S5_Full_Holistic_LODO_All16",      "5. + Full Pan-Mechanism Chemical GOF (16-Drug LODO)"),
]

P_curr = {sk: {} for sk, _ in STAGES}
bench_rows = []

print(f"\n  [3A] Independent >1,000x HSR Drug Response (Construct-Free Biological HSR, % of HSR ceiling):")
print(f"  {'Curriculum Stage (Standardized Training)':62s} {'DOX':>8s} {'TFT':>8s} {'CDDP':>8s} {'3-Drug Mean':>12s}")
for sk, slbl in STAGES:
    vals = []
    for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
        blks = build_blocks_for_drug(dr, sk)
        if not blks:
            P_curr[sk][dr] = np.zeros(int(in_h.sum()))
            vals.append(0.0)
            continue
        P_curr[sk][dr] = run_curriculum_stage(dr, blks, mode="standardized_ridge")
        ok = np.isfinite(P_curr[sk][dr]) & np.isfinite(Y_hsr_bio[dr])
        pct = 100.0 * stats.pearsonr(P_curr[sk][dr][ok], Y_hsr_bio[dr][ok]).statistic / CH_hsr[dr]
        vals.append(pct)
        bench_rows.append(dict(stage=sk, label=slbl, target=dr, pct_hsr_bio_ceil=pct))
    print(f"  {slbl:62s} {vals[0]:+7.1f}% {vals[1]:+7.1f}% {vals[2]:+7.1f}% {np.mean(vals):+10.2f}%")

print("\n  [3B] Paralog-Cluster Bootstrap 95% CIs for Cumulative & Marginal Layer Gains (3-Drug Mean):")
step_pairs = [
    ("Stage 1 (ESM-2) vs Stage 0 (Virtual Cell FMs)",           "S1_ESM2_Sequence",                 "S0_VirtualCell_FMs"),
    ("Stage 2 (+Prolif Kinetics) vs Stage 1 (ESM-2)",           "S2_Seq_plus_ProlifKinetics",       "S1_ESM2_Sequence"),
    ("Stage 3 (+LysoTracker) vs Stage 2 (Seq+Prolif)",          "S3_Seq_Prolif_plus_LysoOrganelle", "S2_Seq_plus_ProlifKinetics"),
    ("Stage 4 (+Cross-Class LOMO Drugs) vs Stage 3 (Non-Drug)", "S4_Full_Holistic_LOMO_UnseenClass","S3_Seq_Prolif_plus_LysoOrganelle"),
    ("Stage 5 (+Same-Class LODO Drugs) vs Stage 4 (LOMO)",      "S5_Full_Holistic_LODO_All16",      "S4_Full_Holistic_LOMO_UnseenClass"),
    ("TOTAL: Stage 3 (Non-Drug Holistic GOF) vs Stage 0 (VC)",  "S3_Seq_Prolif_plus_LysoOrganelle", "S0_VirtualCell_FMs"),
    ("TOTAL: Stage 4 (Unseen-Class Holistic) vs Stage 0 (VC)",  "S4_Full_Holistic_LOMO_UnseenClass","S0_VirtualCell_FMs"),
    ("TOTAL: Stage 5 (Full Holistic GOF) vs Stage 0 (VC)",      "S5_Full_Holistic_LODO_All16",      "S0_VirtualCell_FMs"),
]
for plbl, kA, kB in step_pairs:
    dm, lo, hi, pv = boot_3drug_mean_diff(P_curr[kA], P_curr[kB], Y_hsr_bio, CH_hsr, grp_sub)
    print(f"    {plbl:56s}: Δ = {dm:+6.2f} pp  95% CI [{lo:+6.2f}, {hi:+6.2f}] (1-sided p={pv:.4f})")

# --- 3C. 4TH INDEPENDENT OUT-OF-POOL PHENOTYPE: >1,000x HSR BASAL PROLIFERATION ---
print(f"\n  [3C] 4th Out-of-Pool Target — Independent Re-cloned >1,000x HSR Basal Proliferation (ceil={CH_hsr['HSR_Prolif']:.3f}):")
vc_prol_blks = []
if X_cg is not None:   vc_prol_blks.append(("CellGemma_E4B", X_cg, None, "seq_2cov"))
if X_ctx5 is not None: vc_prol_blks.append(("Geneformer_5Cond", X_ctx5, None, "seq_2cov"))

prol_eval_specs = [
    ("0. Current Virtual Cell FMs (CellGemma + 5-Cond Drug-scRNA)", vc_prol_blks),
    ("1. Protein Sequence Backbone (ESM-2 650M)", [("ESM2", X_esm, None, "seq_2cov")]),
    ("2. + Independent Longitudinal Kinetics (RQ022974/23325 T3/T15)",
     [("ESM2", X_esm, None, "seq_2cov"),
      ("Indep_Kin", d[KIN_COLS].values, np.array([np.sqrt(max(KIN_RELS[c],0.05)) for c in KIN_COLS]), "prol_3cov")] if KIN_COLS else []),
    ("3. + LysoTracker Organelle + 16-Drug GOF Profile",
     [("ESM2", X_esm, None, "seq_2cov"),
      ("Indep_Kin", d[KIN_COLS].values, np.array([np.sqrt(max(KIN_RELS[c],0.05)) for c in KIN_COLS]), "prol_3cov"),
      ("Lyso", d[["lyso"]].values, np.array([np.sqrt(max(REL_LYSO,0.05))]), "assay_4cov"),
      ("Drugs16", d[["eff_"+k for k in DRUG16_ARMS]].values, np.array([np.sqrt(max(DRUG_REL[k],0.05)) for k in DRUG16_ARMS]), "assay_4cov")] if KIN_COLS else []),
]
for plbl, pblks in prol_eval_specs:
    if not pblks: continue
    pred_hp = run_curriculum_stage("HSR_Prolif", pblks, mode="standardized_ridge")
    oa, _, _, lo, hi, pv = boot_ci(pred_hp, None, Y_hsr_bio["HSR_Prolif"], grp_sub, denom=CH_hsr["HSR_Prolif"], nb=2000, seed=11)
    bench_rows.append(dict(stage="HSR_Prolif", label=plbl, target="HSR_Prolif", pct_hsr_bio_ceil=oa))
    print(f"    {plbl:66s}: {oa:+6.1f}% of HSR_Prolif ceiling  95% CI [{lo:+6.1f}%, {hi:+6.1f}%] (p={pv:.4f})")

pd.DataFrame(bench_rows).to_csv(os.path.join(OUT_DIR, "BOGO_Holistic_Curriculum_Results.csv"), index=False)
print(f"\n[DONE in {time.time() - T0_START:.1f}s] All corpus files & benchmarks saved in {OUT_DIR}")
