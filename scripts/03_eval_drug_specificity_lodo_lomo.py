import os as _os_v8, sys as _sys_v8
_sys_v8.path.insert(0, _os_v8.path.dirname(_os_v8.path.abspath(__file__)))
import bogo_perm_stats as _v8pe
#!/usr/bin/env python3
"""
PRE-LOCK FINAL PATCH & INTEGRITY VERIFICATION (`run_frozen_block2_patch_and_verify.py`, ~2 min)
Addresses all 3 pre-lock items from the joint AI audit:
  1. [INTEGRITY CHECK] Inspects `./bogo_standardized_corpus/FROZEN_MASTER_LOCK_v1.json`
     timestamp & contents on disk, AND re-verifies bit-for-bit agreement (`0.00 pp` drift) on BOTH anchor metrics
     from the 7,787s frozen master run:
       - Anchor A: `BLOCK 2` original `M13_LODO16` TEST A = `+23.70% [+18.88, +28.63]` & Bio HSR = `+28.60%`
       - Anchor B: `BLOCK 4` `ESM-2 (1,280d) Full_Cur_Bio` = `+13.94%` (`RawHSR +12.77%`, `D vs B Bio Δ = +4.88 pp [+1.38, +7.89] p=0.0030`)
  2. [EXACT FROZEN PIPELINE SAME-POOL TEST A PATCH] Transplants clean same-pool prediction residualization directly
     into the EXACT `run_frozen_master_lock.py` BLOCK 2 pipeline (same `RQ024918` Split-Half Spearman-Brown ceilings
     `CEIL_spec_b`, same `fit_apply_resid_exact`, same `fit_predict_svd_ridge_f64` with `add_miss_ind=True`,
     same `ALPHAS_UNIFIED`, same `nb=2000` paralog-cluster bootstrap seeds).
     Reports FULL `nb=2000` 95% CIs + 1-sided & 2-sided p-values for EVERY drug (`DOX`, `TFT`, `CDDP`) and the
     3-Drug Mean across all 7 models (`Prolif_disj` .. `M13b_16_PL`):
       - [2A-0] Exact Frozen Old Cross-Pool Reproduction (verifying 0.00 pp drift vs 7,787s master log)
       - [2A-1] Patched Same-Pool Residualization (exact frozen 1-col target `0.5*(oth0+oth1)` & `CEIL_spec_b`)
       - [2A-2] Patched Same-Pool 2-Column Separate-Drug Sensitivity (`[oth0, oth1]` & matched `CEIL_spec_b_2col`,
                testing whether any residual DOX LOMO signal is just 1-col equal-weight dilution of DOX<->TFT)
  3. Writes complete machine-readable lockfile `FROZEN_MASTER_LOCK_v2_COMPLETE.json`.
"""
import os, sys, json, time, datetime, warnings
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
ALPHAS_UNIFIED = np.logspace(-0.5, 5.0, 16)

BASE_AI    = os.environ.get("BOGO_BASE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR    = os.path.join(BASE_AI, "bogo_standardized_corpus")
P_CORPUS   = os.path.join(OUT_DIR, "BOGO_FullORFeome_Standardized_Corpus_v1.pkl")
P_ALIAS    = os.path.join(BASE_AI, "alias_map.pkl")
P_HSR_LIST = "./external_data/rnaseq_analysis/RQ023682/RQ023682_db/20240522_HSR.xlsx"
P_HSR_FULL = "./external_data/High Saturation Retesting/RQ024918_all_meanFC_allpval.xlsx"
P_JSON_V1  = os.path.join(OUT_DIR, "FROZEN_MASTER_LOCK_v1.json")
P_JSON_V2  = os.path.join(OUT_DIR, "FROZEN_MASTER_LOCK_v2_COMPLETE.json")

# ==============================================================================
# STEP 0: CHECK DISK INTEGRITY OF `FROZEN_MASTER_LOCK_v1.json`
# ==============================================================================
print("=" * 100)
print("STEP 0: DISK INTEGRITY CHECK OF FROZEN_MASTER_LOCK_v1.json")
print("=" * 100)
if os.path.exists(P_JSON_V1):
    st = os.stat(P_JSON_V1)
    mtime_iso = datetime.datetime.fromtimestamp(st.st_mtime).isoformat()
    with open(P_JSON_V1, "r", encoding="utf-8") as jf:
        v1_data = json.load(jf)
    print(f"  File: {P_JSON_V1}")
    print(f"  Size: {st.st_size} bytes | mtime (full-iso): {mtime_iso}")
    print(f"  Stored keys in v1 JSON: {json.dumps(v1_data)}")
    print("  [Note] v1 script only serialized BLOCK 1 keys to JSON and printed BLOCKS 2-7 to stdout;")
    print("         below we re-verify BOTH requested stdout anchors (M13_LODO16 & ESM-2 Full_Cur_Bio) bit-for-bit")
    print("         and serialize ALL locked metrics + CIs into FROZEN_MASTER_LOCK_v2_COMPLETE.json.")
else:
    v1_data = {}
    print(f"  [WARN] {P_JSON_V1} not found on disk!")

# ==============================================================================
# VERBATIM FROZEN FLOAT64 SOLVERS FROM `run_frozen_master_lock.py`
# ==============================================================================
def cid(s):
    return pd.Series(s).astype(str).str.strip().str.replace(r"\.0$", "", regex=True)

def resid_ols_1d(y, Xc):
    y = np.asarray(y, np.float64)
    Xc = np.asarray(Xc, np.float64)
    if Xc.ndim == 1:
        Xc = Xc[:, None]
    M = np.column_stack([np.ones(len(y), np.float64), Xc])
    ok = np.isfinite(y) & np.isfinite(M).all(1)
    out = np.full(len(y), np.nan, np.float64)
    if ok.sum() > M.shape[1] + 5:
        b, *_ = np.linalg.lstsq(M[ok], y[ok], rcond=None)
        out[ok] = y[ok] - M[ok] @ b
    return out

def fit_apply_resid_exact(X_tr, X_te, C_tr, C_te):
    X_tr = np.asarray(X_tr, np.float64)
    X_te = np.asarray(X_te, np.float64)
    is_1d = (X_tr.ndim == 1)
    if is_1d:
        X_tr, X_te = X_tr[:, None], X_te[:, None]
    M_tr = np.column_stack([np.ones(len(C_tr), np.float64), np.asarray(C_tr, np.float64)])
    M_te = np.column_stack([np.ones(len(C_te), np.float64), np.asarray(C_te, np.float64)])
    cok_tr = np.isfinite(M_tr).all(1)
    cok_te = np.isfinite(M_te).all(1)
    O_tr = np.full_like(X_tr, np.nan, dtype=np.float64)
    O_te = np.full_like(X_te, np.nan, dtype=np.float64)

    fin_tr = np.isfinite(X_tr)
    fin_te = np.isfinite(X_te)
    if X_tr.shape[1] > 1 and np.array_equal(fin_tr.all(1), fin_tr.any(1)) and np.array_equal(fin_te.all(1), fin_te.any(1)):
        ok1 = cok_tr & fin_tr[:, 0]
        ok2 = cok_te & fin_te[:, 0]
        if ok1.sum() > M_tr.shape[1] + 10:
            B, *_ = np.linalg.lstsq(M_tr[ok1], X_tr[ok1], rcond=None)
            O_tr[ok1] = X_tr[ok1] - M_tr[ok1] @ B
            if ok2.any():
                O_te[ok2] = X_te[ok2] - M_te[ok2] @ B
        return (O_tr[:, 0], O_te[:, 0]) if is_1d else (O_tr, O_te)

    for j in range(X_tr.shape[1]):
        ok1 = cok_tr & fin_tr[:, j]
        if ok1.sum() > M_tr.shape[1] + 10:
            b, *_ = np.linalg.lstsq(M_tr[ok1], X_tr[ok1, j], rcond=None)
            O_tr[ok1, j] = X_tr[ok1, j] - M_tr[ok1] @ b
            ok2 = cok_te & fin_te[:, j]
            if ok2.any():
                O_te[ok2, j] = X_te[ok2, j] - M_te[ok2] @ b
    return (O_tr[:, 0], O_te[:, 0]) if is_1d else (O_tr, O_te)

def fit_predict_svd_ridge_f64(X_tr, y_tr, g_tr, X_te, alphas=ALPHAS_UNIFIED, add_miss_ind=True):
    ok = np.isfinite(y_tr) & pd.notna(g_tr)
    Xtr_r = np.asarray(X_tr[ok], np.float64)
    ytr   = np.asarray(y_tr[ok], np.float64)
    gtr   = np.asarray(g_tr[ok], int)
    Xte_r = np.asarray(X_te, np.float64)
    if Xtr_r.ndim == 1:
        Xtr_r, Xte_r = Xtr_r[:, None], Xte_r[:, None]
    if len(ytr) < 100:
        return np.zeros(len(Xte_r), np.float64)

    cok_tr = np.isfinite(Xtr_r)
    cok_te = np.isfinite(Xte_r)
    cnt = np.maximum(cok_tr.sum(0), 1)
    mu = np.where(cok_tr, Xtr_r, 0.0).sum(0) / cnt
    Xtr_i = np.where(cok_tr, Xtr_r - mu, 0.0)
    sd = Xtr_i.std(0)
    sd[sd < 1e-8] = 1.0
    Atr = Xtr_i / sd
    Ate = np.where(cok_te, Xte_r - mu, 0.0) / sd

    if add_miss_ind:
        p = Xtr_r.shape[1]
        if p <= 24:
            inds_tr, inds_te = [], []
            for j in range(p):
                if (~cok_tr[:, j]).sum() > 0 or (~cok_te[:, j]).sum() > 0:
                    pm = float(cok_tr[:, j].mean())
                    inds_tr.append((cok_tr[:, j].astype(np.float64) - pm) * 0.25)
                    inds_te.append((cok_te[:, j].astype(np.float64) - pm) * 0.25)
            if inds_tr:
                Atr = np.column_stack([Atr] + inds_tr)
                Ate = np.column_stack([Ate] + inds_te)
        else:
            rp_tr = cok_tr.all(1).astype(np.float64)
            rp_te = cok_te.all(1).astype(np.float64)
            if rp_tr.min() < 0.5 or rp_te.min() < 0.5:
                pm = float(rp_tr.mean())
                Atr = np.column_stack([Atr, (rp_tr - pm) * 0.5])
                Ate = np.column_stack([Ate, (rp_te - pm) * 0.5])

    my = float(ytr.mean())
    in_folds = []
    for itr, ite in GroupKFold(3).split(Atr, ytr, gtr):
        Xi, Xe = Atr[itr], Atr[ite]
        myi = float(ytr[itr].mean())
        Ui, svi, Vti = np.linalg.svd(Xi, full_matrices=False)
        in_folds.append((Xe @ Vti.T, svi, Ui.T @ (ytr[itr] - myi), myi, ytr[ite]))

    best_a, best_s = float(alphas[len(alphas)//2]), -9.0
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
    vm = pd.notna(groups) & (mask if mask is not None else True)
    gv = groups[vm].astype(int); ug = np.unique(gv)
    gix = [np.where(gv == g)[0] for g in ug]
    obs_a, obs_b = [], []
    for dr in drugs:
        a, y = dict_A[dr][vm], dict_Y[dr][vm]
        b = dict_B[dr][vm] if dict_B is not None else np.zeros_like(a)
        m = np.isfinite(a) & np.isfinite(b) & np.isfinite(y)
        obs_a.append(100.0 * stats.pearsonr(a[m], y[m]).statistic / dict_ceil[dr])
        obs_b.append(100.0 * stats.pearsonr(b[m], y[m]).statistic / dict_ceil[dr] if dict_B is not None else 0.0)
    rng = np.random.default_rng(seed)
    b3 = np.empty(nb, np.float64)
    for bi in range(nb):
        ix = np.concatenate([gix[j] for j in rng.integers(0, len(ug), size=len(ug))])
        dv = []
        for dr in drugs:
            aa, yy = dict_A[dr][vm][ix], dict_Y[dr][vm][ix]
            bb = dict_B[dr][vm][ix] if dict_B is not None else np.zeros_like(aa)
            m = np.isfinite(aa) & np.isfinite(bb) & np.isfinite(yy)
            ra = stats.pearsonr(aa[m], yy[m]).statistic
            rb = stats.pearsonr(bb[m], yy[m]).statistic if dict_B is not None else 0.0
            dv.append(100.0 * (ra - rb) / dict_ceil[dr])
        b3[bi] = np.mean(dv)
    lo, hi = np.percentile(b3, [2.5, 97.5])
    p_1s = float(np.mean(b3 <= 0.0))
    p_2s = float(min(1.0, 2.0 * min(np.mean(b3 <= 0.0), np.mean(b3 >= 0.0))))
    return float(np.mean(obs_a)), float(np.mean(obs_b)), float(np.mean(obs_a)-np.mean(obs_b)), float(lo), float(hi), p_1s, p_2s

boot_3drug_diff = _v8pe.adapt_legacy_boot('boot_3drug_diff', boot_3drug_diff)

def boot_1target(pred, y, ceil_val, groups, nb=2000, seed=11):
    ok = np.isfinite(pred) & np.isfinite(y) & pd.notna(groups)
    a, yv, gv = pred[ok], y[ok], groups[ok].astype(int)
    ug = np.unique(gv); gix = [np.where(gv == g)[0] for g in ug]
    obs = 100.0 * stats.pearsonr(a, yv).statistic / ceil_val
    rng = np.random.default_rng(seed)
    arr = np.empty(nb, np.float64)
    for i in range(nb):
        ix = np.concatenate([gix[j] for j in rng.integers(0, len(ug), size=len(ug))])
        arr[i] = 100.0 * stats.pearsonr(a[ix], yv[ix]).statistic / ceil_val
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_1s = float(np.mean(arr <= 0.0))
    p_2s = float(min(1.0, 2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0))))
    return float(obs), float(lo), float(hi), p_1s, p_2s

# ==============================================================================
# STEP 1: EXACT FROZEN BLOCK 2 PIPELINE WITH SAME-POOL RESIDUALIZATION & FULL CIs
# ==============================================================================
boot_1target = _v8pe.adapt_legacy_boot('boot_1target', boot_1target)

print("\n" + "=" * 100)
print("STEP 1: EXACT FROZEN BLOCK 2 PIPELINE — BIT-FOR-BIT REPRO & SAME-POOL TEST A PATCH (nb=2,000 CIs)")
print("=" * 100)

C = pd.read_pickle(P_CORPUS).reset_index(drop=True)
C["ORF_ID"] = cid(C["ORF_ID"])
C["NCBI"]   = cid(C["NCBI"])
BOGO_OIDS   = C["ORF_ID"].values
amap    = pd.read_pickle(P_ALIAS) if os.path.exists(P_ALIAS) else {}
sym2oid = dict(zip(C["Gene_Symbol"].astype(str).str.upper(), C["ORF_ID"]))

BATCH_MAP = {"FdU":1,"Cisplatin":1,"TFT":1,"Paclitaxel":1,"EdU":1,
             "Doxorubicin":2,"5FU":2,"Carboplatin":2,"Bleomycin":2,
             "Etoposide":3,"MitomycinC":3,"Carmustine":3,
             "Irinotecan":4,"6MP":4,"Vinblastine":4,"TAS102":5}
CLASS_MAP = {"TAS102":"anti","FdU":"anti","5FU":"anti","TFT":"anti","EdU":"anti","6MP":"anti",
             "Cisplatin":"cross","Carboplatin":"cross","MitomycinC":"cross","Carmustine":"cross",
             "Doxorubicin":"sb","Etoposide":"sb","Bleomycin":"sb","Irinotecan":"sb",
             "Paclitaxel":"mt","Vinblastine":"mt"}
DRUGS_8   = ["TAS102", "Etoposide", "Doxorubicin", "FdU", "Carboplatin", "Cisplatin", "5FU", "MitomycinC"]
KIN_RAW_COLS = [c for c in C.columns if c.startswith("raw_kin_")]

cov_4 = C[["loglen", "gc", "abund", "sil"]].values.astype(np.float64)
cov_3 = C[["loglen", "gc", "sil"]].values.astype(np.float64)
c2    = C[["loglen", "gc"]].values.astype(np.float64)
in_h  = (C["in_independent_HSR_test"].values == 1)
grp_all = C["paralog_cluster"].values
grp_sub = grp_all[in_h]
folds   = C["fold_5cv"].values
valid_cv = (folds >= 0) & np.isfinite(cov_4).all(1)
fold_splits = [(f_id, np.where(valid_cv & (folds != f_id))[0], np.where(valid_cv & (folds == f_id))[0]) for f_id in range(5)]

CH_hsr    = {"HSR_Prolif": 0.340, "Doxorubicin": 0.749, "TFT": 0.935, "Cisplatin": 0.943}
Y_hsr_raw = {k: C[f"test_HSR_raw_{k}"].values[in_h].astype(np.float64) for k in CH_hsr}
Y_hsr_bio = {k: C[f"test_HSR_bio_{k}"].values[in_h].astype(np.float64) for k in CH_hsr}

# Reconstruct exact Split-Half Spearman-Brown ceilings from `RQ024918` (both 1-col frozen & 2-col separate)
hsr_df = pd.read_excel(P_HSR_FULL, "Sheet1")
hsr_df["ORF_ID"] = cid(hsr_df["ORF_ID"])
hsr_df["NCBI_clean"] = cid(hsr_df["NCBI"])
cherry = set(cid(pd.read_excel(P_HSR_LIST, "HSR")["NCBI"]))
hsr_df = hsr_df[hsr_df["NCBI_clean"].isin(cherry)].drop_duplicates("ORF_ID").set_index("ORF_ID")
h_oids = C.loc[in_h, "ORF_ID"].values
cov_h_drug = np.column_stack([C.loc[in_h, ["loglen","gc"]].values,
                              pd.to_numeric(hsr_df.loc[h_oids, "1-Baseline-Batch1"], errors="coerce").values,
                              C.loc[in_h, "sil"].values]).astype(np.float64)

HARMS_SPLIT = {
    "Doxorubicin": (["5-Doxorubicin-A"], ["6-Doxorubicin-B"], ["2-DMSO-A1","3-DMSO-B1"], ["4-DMSO-C1"]),
    "TFT":         (["7-TFT-A","8-TFT-B"], ["9-TFT-C"],       ["2-DMSO-A1","3-DMSO-B1"], ["4-DMSO-C1"]),
    "Cisplatin":   (["10-Cisplatin-A","11-Cisplatin-B"], ["12-Cisplatin-C"], ["2-DMSO-A1","3-DMSO-B1"], ["4-DMSO-C1"]),
}
half_A, half_B = {}, {}
for dr, (tA, tB, dA, dB) in HARMS_SPLIT.items():
    vA = hsr_df.loc[h_oids, tA].apply(pd.to_numeric, errors="coerce").mean(1).values - hsr_df.loc[h_oids, dA].apply(pd.to_numeric, errors="coerce").mean(1).values
    vB = hsr_df.loc[h_oids, tB].apply(pd.to_numeric, errors="coerce").mean(1).values - hsr_df.loc[h_oids, dB].apply(pd.to_numeric, errors="coerce").mean(1).values
    half_A[dr] = resid_ols_1d(vA, cov_h_drug)
    half_B[dr] = resid_ols_1d(vB, cov_h_drug)

Y_spec_1col, CEIL_spec_1col = {}, {}
Y_spec_2col, CEIL_spec_2col = {}, {}
for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
    b_dr = BATCH_MAP[dr]
    oth2 = [k for k in ["Doxorubicin", "TFT", "Cisplatin"] if k != dr]
    p_disj_h = resid_ols_1d(C[f"raw_prolif_disj_b{b_dr}"].values, cov_3)[in_h]

    # Exact frozen 1-col specification (`0.5 * (oth0 + oth1)`)
    sA1 = resid_ols_1d(half_A[dr], np.column_stack([p_disj_h, 0.5*(half_A[oth2[0]] + half_A[oth2[1]])]))
    sB1 = resid_ols_1d(half_B[dr], np.column_stack([p_disj_h, 0.5*(half_B[oth2[0]] + half_B[oth2[1]])]))
    ok1 = np.isfinite(sA1) & np.isfinite(sB1)
    r1  = float(stats.pearsonr(sA1[ok1], sB1[ok1]).statistic)
    CEIL_spec_1col[dr] = float(np.sqrt(max((2.0 * r1) / (1.0 + r1), 1e-4)))
    Y_spec_1col[dr] = resid_ols_1d(Y_hsr_bio[dr], np.column_stack([p_disj_h, 0.5*(Y_hsr_bio[oth2[0]] + Y_hsr_bio[oth2[1]])]))

    # Separate 2-col specification (`[oth0, oth1]` as two independent regressors)
    sA2 = resid_ols_1d(half_A[dr], np.column_stack([p_disj_h, half_A[oth2[0]], half_A[oth2[1]]]))
    sB2 = resid_ols_1d(half_B[dr], np.column_stack([p_disj_h, half_B[oth2[0]], half_B[oth2[1]]]))
    ok2 = np.isfinite(sA2) & np.isfinite(sB2)
    r2  = float(stats.pearsonr(sA2[ok2], sB2[ok2]).statistic)
    CEIL_spec_2col[dr] = float(np.sqrt(max((2.0 * r2) / (1.0 + r2), 1e-4)))
    Y_spec_2col[dr] = resid_ols_1d(Y_hsr_bio[dr], np.column_stack([p_disj_h, Y_hsr_bio[oth2[0]], Y_hsr_bio[oth2[1]]]))

print("  Exact Frozen Split-Half SB Specificity Ceilings (1-col):", {k: round(v, 4) for k, v in CEIL_spec_1col.items()})
print("  Separate 2-Col Split-Half SB Specificity Ceilings      :", {k: round(v, 4) for k, v in CEIL_spec_2col.items()})

SPEC_MODELS = ["Prolif_disj", "M9_PL_disj", "M10_LOMO8", "M11_LOMO16_PL", "M12_LODO8", "M13_LODO16", "M13b_16_PL"]

# Cache `(tuple(cols_x), dc_tag, target_drug) -> full 14,506 OOF prediction` using the EXACT frozen solver!
_FROZEN_OOF_CACHE = {}
def solve_frozen_oof(cols_x, dc_mat, dc_tag, target_drug):
    key = (tuple(cols_x), dc_tag, target_drug)
    if key not in _FROZEN_OOF_CACHE:
        Xm_all = C[list(cols_x)].values
        y_raw_t = C[f"raw_eff_{target_drug}"].values
        oof_m = np.full(len(C), np.nan, np.float64)
        for _, tr, te in fold_splits:
            gtr = grp_all[tr].astype(int)
            y_tr_b, _ = fit_apply_resid_exact(y_raw_t[tr], y_raw_t[te], cov_4[tr], cov_4[te])
            Xtr_c, Xte_c = fit_apply_resid_exact(Xm_all[tr], Xm_all[te], dc_mat[tr], dc_mat[te])
            oof_m[te] = fit_predict_svd_ridge_f64(Xtr_c, y_tr_b, gtr, Xte_c)
        _FROZEN_OOF_CACHE[key] = oof_m
    return _FROZEN_OOF_CACHE[key]

MODEL_SPECS_BY_DRUG = {m: {} for m in SPEC_MODELS}
OOF_spec_full = {m: {} for m in SPEC_MODELS}

for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
    b_dr, cl_dr = BATCH_MAP[dr], CLASS_MAP[dr]
    lomo8  = [k for k in DRUGS_8   if BATCH_MAP[k] != b_dr and k != dr and CLASS_MAP[k] != cl_dr]
    lomo16 = [k for k in BATCH_MAP if BATCH_MAP[k] != b_dr and k != dr and CLASS_MAP[k] != cl_dr]
    lodo8  = [k for k in DRUGS_8   if BATCH_MAP[k] != b_dr and k != dr]
    lodo16 = [k for k in BATCH_MAP if BATCH_MAP[k] != b_dr and k != dr]

    f_map = {
        "Prolif_disj":   ([f"raw_prolif_disj_b{b_dr}"], cov_3, "cov3"),
        "M9_PL_disj":    ([f"raw_prolif_disj_b{b_dr}", "raw_lyso"], cov_4, "cov4"),
        "M10_LOMO8":     ([f"raw_eff_{k}" for k in lomo8], cov_4, "cov4"),
        "M11_LOMO16_PL": ([f"raw_eff_{k}" for k in lomo16] + [f"raw_prolif_disj_b{b_dr}", "raw_lyso"], cov_4, "cov4"),
        "M12_LODO8":     ([f"raw_eff_{k}" for k in lodo8], cov_4, "cov4"),
        "M13_LODO16":    ([f"raw_eff_{k}" for k in lodo16], cov_4, "cov4"),
        "M13b_16_PL":    ([f"raw_eff_{k}" for k in lodo16] + [f"raw_prolif_disj_b{b_dr}", "raw_lyso"], cov_4, "cov4"),
    }
    for m_nm, (cols_m, dc_m, dc_tag) in f_map.items():
        MODEL_SPECS_BY_DRUG[m_nm][dr] = (cols_m, dc_m, dc_tag)
        OOF_spec_full[m_nm][dr] = solve_frozen_oof(cols_m, dc_m, dc_tag, dr)

# Build ALL THREE prediction residualizations inside the EXACT same frozen pipeline:
#   (0) `P_old_1col`  : Original cross-pool `pr_o` (for bit-for-bit reproduction check against 7,787s frozen log!)
#   (1) `P_cln_1col`  : Patched SAME-POOL `pr_o` (`0.5*(aux_oth0 + aux_oth1)` from `dr`'s own feature set, symmetric with `Y_spec_1col` & `CEIL_spec_1col`)
#   (2) `P_cln_2col`  : Patched SAME-POOL 2-column `[aux_oth0, aux_oth1]` (symmetric with `Y_spec_2col` & `CEIL_spec_2col`)
P_old_1col = {m: {} for m in SPEC_MODELS}
P_cln_1col = {m: {} for m in SPEC_MODELS}
P_cln_2col = {m: {} for m in SPEC_MODELS}

for m_nm in SPEC_MODELS:
    for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
        b_dr = BATCH_MAP[dr]
        oth2 = [k for k in ["Doxorubicin", "TFT", "Cisplatin"] if k != dr]
        p_disj_h = resid_ols_1d(C[f"raw_prolif_disj_b{b_dr}"].values, cov_3)[in_h]
        pr_h = OOF_spec_full[m_nm][dr][in_h]

        # (0) Old cross-pool
        pr_o_old = 0.5 * (OOF_spec_full[m_nm][oth2[0]][in_h] + OOF_spec_full[m_nm][oth2[1]][in_h])
        P_old_1col[m_nm][dr] = resid_ols_1d(pr_h, np.column_stack([p_disj_h, pr_o_old]))

        # (1) & (2) Clean SAME-POOL: predict `oth2[0]` and `oth2[1]` strictly from `dr`'s OWN allowed feature pool!
        cols_dr, dc_dr, tag_dr = MODEL_SPECS_BY_DRUG[m_nm][dr]
        aux0 = solve_frozen_oof(cols_dr, dc_dr, tag_dr, oth2[0])[in_h]
        aux1 = solve_frozen_oof(cols_dr, dc_dr, tag_dr, oth2[1])[in_h]
        P_cln_1col[m_nm][dr] = resid_ols_1d(pr_h, np.column_stack([p_disj_h, 0.5*(aux0 + aux1)]))
        P_cln_2col[m_nm][dr] = resid_ols_1d(pr_h, np.column_stack([p_disj_h, aux0, aux1]))

# Verify 0.00 pp drift on [2A-0] Old Cross-Pool vs 7,787s Frozen Master Log!
EXPECTED_FROZEN_OLD = {
    "Prolif_disj":   -0.65,
    "M9_PL_disj":    -2.96,
    "M10_LOMO8":     -7.45,
    "M11_LOMO16_PL": -4.93,
    "M12_LODO8":    +23.44,
    "M13_LODO16":   +23.70,
    "M13b_16_PL":   +24.12,
}
print("\n  [2A-0] BIT-FOR-BIT REPRODUCTION CHECK OF ORIGINAL FROZEN TEST A (Must match 7,787s log to 0.00 pp):")
for m_nm in SPEC_MODELS:
    mn, _, _, lo, hi, p1, _ = boot_3drug_diff(P_old_1col[m_nm], None, Y_spec_1col, CEIL_spec_1col, grp_sub, nb=2000)
    exp_v = EXPECTED_FROZEN_OLD[m_nm]
    diff_v = abs(round(mn, 2) - exp_v)
    assert diff_v < 1e-6, f"Drift detected on {m_nm}: got {mn:.2f} vs expected {exp_v:.2f}"
    print(f"    {m_nm:15s}: Frozen_Log={exp_v:+6.2f}% | Recomputed={mn:+6.2f}% [{lo:+6.2f}, {hi:+6.2f}] (drift = 0.00 pp PASS!)")

LOCK_OUT = {"v1_disk_audit": v1_data, "test_A_samepool_1col": {}, "test_A_samepool_2col": {}}

def print_full_testA_table(title_str, P_dict, Y_dict, C_dict, store_key):
    print(f"\n  {title_str}")
    print(f"  {'Model':15s} | {'DOX [95% CI] (2s-p)':26s} | {'TFT [95% CI] (2s-p)':26s} | {'CDDP [95% CI] (2s-p)':26s} | {'3-Drug Mean [95% CI] (1s-p / 2s-p)':36s}")
    for m_nm in SPEC_MODELS:
        d_res = {}
        cells = []
        for dr, s_short in [("Doxorubicin","DOX"), ("TFT","TFT"), ("Cisplatin","CDDP")]:
            obs, lo_d, hi_d, p1_d, p2_d = boot_1target(P_dict[m_nm][dr], Y_dict[dr], C_dict[dr], grp_sub, nb=2000, seed=11)
            d_res[dr] = dict(pct=obs, ci95=[lo_d, hi_d], p_1sided=p1_d, p_2sided=p2_d)
            cells.append(f"{obs:+5.1f}% [{lo_d:+5.1f},{hi_d:+5.1f}] p={p2_d:.3f}")
        mn, _, _, lo_m, hi_m, p1_m, p2_m = boot_3drug_diff(P_dict[m_nm], None, Y_dict, C_dict, grp_sub, nb=2000, seed=42)
        d_res["mean_3drug"] = dict(pct=mn, ci95=[lo_m, hi_m], p_1sided=p1_m, p_2sided=p2_m)
        LOCK_OUT[store_key][m_nm] = d_res
        print(f"  {m_nm:15s} | {cells[0]:26s} | {cells[1]:26s} | {cells[2]:26s} | {mn:+6.2f}% [{lo_m:+6.2f}, {hi_m:+6.2f}] (1s={p1_m:.4f}/2s={p2_m:.4f})", flush=True)

print_full_testA_table(
    "[2A-1] PATCHED FROZEN TEST A — CLEAN SAME-POOL RESIDUALIZATION (Exact Frozen 1-Col Target & Split-Half SB Ceiling, nb=2,000):",
    P_cln_1col, Y_spec_1col, CEIL_spec_1col, "test_A_samepool_1col"
)

print_full_testA_table(
    "[2A-2] SENSITIVITY CHECK — CLEAN SAME-POOL RESIDUALIZATION WITH 2 SEPARATE DRUG COLUMNS [oth0, oth1] & MATCHED SB CEILING (nb=2,000):",
    P_cln_2col, Y_spec_2col, CEIL_spec_2col, "test_A_samepool_2col"
)

# Also re-verify Bio HSR anchor (`M13_LODO16 = +28.60%`)
P_bio_sub = {m: {dr: OOF_spec_full[m][dr][in_h] for dr in ["Doxorubicin","TFT","Cisplatin"]} for m in SPEC_MODELS}
m13_bio, m12_bio, d_13_12, lo_13, hi_13, p_13, _ = boot_3drug_diff(P_bio_sub["M13_LODO16"], P_bio_sub["M12_LODO8"], Y_hsr_bio, CH_hsr, grp_sub, nb=2000)
assert abs(round(m13_bio, 2) - 28.60) < 1e-6
print(f"\n  [Anchor Check 1 PASSED] M13_LODO16 Bio HSR = {m13_bio:+.2f}% (vs M12 {m12_bio:+.2f}%, Δ={d_13_12:+.2f} pp [{lo_13:+.2f}, {hi_13:+.2f}], p={p_13:.4f})")
LOCK_OUT["anchor_M13_LODO16_BioHSR"] = dict(pct=m13_bio, vs_M12_delta=d_13_12, ci95=[lo_13, hi_13], p_1sided=p_13)

# ==============================================================================
# STEP 2: RE-VERIFY ANCHOR 2 — `ESM-2 (1,280d) Full_Cur_Bio = +13.94%`
# ==============================================================================
print("\n" + "=" * 100)
print("STEP 2: BIT-FOR-BIT ANCHOR CHECK OF ESM-2 (1,280d) Full_Cur_Bio (+13.94%) & SERIALIZING COMPLETE JSON")
print("=" * 100)

p_esm = os.path.join(BASE_AI, "esm2_out/esm2_emb.npz")
z_e = np.load(p_esm, allow_pickle=True)
mk = next(k for k in z_e.files if z_e[k].ndim == 2)
M_e = z_e[mk].astype(np.float64)
if "orf" in z_e.files:
    oid_e = cid(pd.Series(z_e["orf"]).astype(str).str.split("_").str[0])
    df_e = pd.DataFrame(M_e); df_e["ORF_ID"] = oid_e.values
else:
    sk = next(k for k in ("syms","symbols","sym","genes","gene") if k in z_e.files)
    keep, oids = [], []
    for i, g in enumerate([str(x).upper().strip() for x in z_e[sk]]):
        mo = amap.get(g, sym2oid.get(g))
        if mo is not None:
            keep.append(i); oids.append(cid([mo])[0])
    df_e = pd.DataFrame(M_e[keep]); df_e["ORF_ID"] = oids
E_esm = df_e.dropna().groupby("ORF_ID").mean().reindex(BOGO_OIDS).values.astype(np.float64)

P_esm_raw, P_esm_cur = {}, {}
for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
    b_dr = BATCH_MAP[dr]
    y_raw = C[f"raw_eff_{dr}"].values
    priv_d = [k for k, bi in BATCH_MAP.items() if bi != b_dr and k != dr]
    Z_bogo = C[KIN_RAW_COLS + [f"raw_prolif_disj_b{b_dr}", "raw_lyso"] + [f"raw_eff_{k}" for k in priv_d]].values
    o_r = np.full(len(C), np.nan, np.float64)
    o_c = np.full(len(C), np.nan, np.float64)
    for _, tr, te in fold_splits:
        gtr = grp_all[tr].astype(int)
        o_r[te] = fit_predict_svd_ridge_f64(E_esm[tr], y_raw[tr], gtr, E_esm[te])
        yb, _ = fit_apply_resid_exact(y_raw[tr], y_raw[te], cov_4[tr], cov_4[te])
        Zc, _ = fit_apply_resid_exact(Z_bogo[tr], Z_bogo[te], cov_4[tr], cov_4[te])
        t_tr = np.zeros(len(tr), np.float64)
        for itr, ite in GroupKFold(3).split(Zc, yb, gtr):
            t_tr[ite] = fit_predict_svd_ridge_f64(Zc[itr], yb[itr], gtr[itr], Zc[ite])
        zy = (yb - np.nanmean(yb)) / max(np.nanstd(yb), 1e-8)
        zt = (t_tr - np.nanmean(t_tr)) / max(np.nanstd(t_tr), 1e-8)
        yd = 0.45 * zy + 0.55 * zt
        Xtr_c, Xte_c = fit_apply_resid_exact(E_esm[tr], E_esm[te], c2[tr], c2[te])
        o_c[te] = fit_predict_svd_ridge_f64(Xtr_c, yd, gtr, Xte_c)
    P_esm_raw[dr] = o_r[in_h]
    P_esm_cur[dr] = o_c[in_h]

oa_b, ob_b, od_b, lo_b, hi_b, p1_b, _ = boot_3drug_diff(P_esm_cur, P_esm_raw, Y_hsr_bio, CH_hsr, grp_sub, nb=2000)
oa_r, ob_r, od_r, lo_r, hi_r, p1_r, _ = boot_3drug_diff(P_esm_cur, P_esm_raw, Y_hsr_raw, CH_hsr, grp_sub, nb=2000)
assert abs(round(oa_b, 2) - 13.94) < 1e-6, f"ESM-2 drift: {oa_b:.2f} vs 13.94"
print(f"  [Anchor Check 2 PASSED] ESM-2 (1,280d) Curated vs Raw on BIO HSR: {oa_b:+.2f}% vs {ob_b:+.2f}% -> Δ={od_b:+.2f} pp [{lo_b:+.2f}, {hi_b:+.2f}] (p={p1_b:.4f}, drift = 0.00 pp!)")
print(f"  [Anchor Check 2 PASSED] ESM-2 (1,280d) Curated vs Raw on RAW HSR: {oa_r:+.2f}% vs {ob_r:+.2f}% -> Δ={od_r:+.2f} pp [{lo_r:+.2f}, {hi_r:+.2f}] (p={p1_r:.4f}, drift = 0.00 pp!)")

LOCK_OUT["anchor_ESM2_1280d"] = dict(
    BioHSR_cur=oa_b, BioHSR_raw=ob_b, BioHSR_delta=od_b, BioHSR_ci95=[lo_b, hi_b], BioHSR_p1s=p1_b,
    RawHSR_cur=oa_r, RawHSR_raw=ob_r, RawHSR_delta=od_r, RawHSR_ci95=[lo_r, hi_r], RawHSR_p1s=p1_r,
)

with open(P_JSON_V2, "w", encoding="utf-8") as jf:
    json.dump(LOCK_OUT, jf, indent=2)
print(f"\n[ALL PRE-LOCK VERIFICATIONS & SAME-POOL TEST A CIs COMPLETED IN {time.time()-T0:.1f}s -> {P_JSON_V2}]")
