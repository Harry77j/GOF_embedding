import os as _os_v8, sys as _sys_v8
_sys_v8.path.insert(0, _os_v8.path.dirname(_os_v8.path.abspath(__file__)))
import bogo_perm_stats as _v8pe
#!/usr/bin/env python3
"""
FINAL PRE-LOCK SYMMETRIC LYSOTRACKER PATCH FOR TEST A (`run_frozen_testA_lyso_symmetric_final.py`, ~35s)
Implements Claude's exact symmetric LysoTracker residualization for `PL_MODELS = {M9_PL_disj, M11_LOMO16_PL, M13b_16_PL}`
inside the verified 0.00-pp-drift frozen BLOCK 2 pipeline, plus `M10b_LOMO16` (pure 16-drug LOMO, no Lyso/Prolif):
  1. Non-PL models (`Prolif_disj`, `M10_LOMO8`, `M10b_LOMO16`, `M12_LODO8`, `M13_LODO16`, n=2,165):
       Target/Ceiling residualized on `[p_disj_h, oth_drugs]`;
       Prediction residualized symmetrically on `[p_disj_h, same_pool_aux_oth_drugs]`.
  2. PL models (`M9_PL_disj`, `M11_LOMO16_PL`, `M13b_16_PL` — which receive `raw_lyso` as input):
       Evaluated under BOTH:
       (A) Exact Complete-Case `lyso_h` (`n = 1,805` LysoTracker-measured HSR ORFs):
           - Symmetric Target + Pred residualized on `[p_disj_h, oth_drugs, lyso_h]`
           - (Also prints Claude's literal target-only `lyso_h` line for 100% transparency)
       (B) Full `n = 2,165` HSR ORFs with `[lyso_h_imp0, lyso_measured_ind]` (matching the Ridge missingness indicator).
  3. Reports BOTH 1-column primary specification (`0.5*(oth0+oth1)`) and 2-column sensitivity (`[oth0, oth1]`)
     with `nb = 2,000` paralog-cluster bootstrap 95% CIs and 1-sided / 2-sided p-values.
  4. Updates `./bogo_standardized_corpus/FROZEN_MASTER_LOCK_v3_FINAL.json`.
"""
import os, sys, json, time, warnings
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
P_HSR_LIST = "./external_data/rnaseq_analysis/RQ023682/RQ023682_db/20240522_HSR.xlsx"
P_HSR_FULL = "./external_data/High Saturation Retesting/RQ024918_all_meanFC_allpval.xlsx"
P_JSON_V2  = os.path.join(OUT_DIR, "FROZEN_MASTER_LOCK_v2_COMPLETE.json")
P_JSON_V3  = os.path.join(OUT_DIR, "FROZEN_MASTER_LOCK_v3_FINAL.json")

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
    fin_tr, fin_te = np.isfinite(X_tr), np.isfinite(X_te)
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
    cok_tr, cok_te = np.isfinite(Xtr_r), np.isfinite(Xte_r)
    cnt = np.maximum(cok_tr.sum(0), 1)
    mu = np.where(cok_tr, Xtr_r, 0.0).sum(0) / cnt
    Xtr_i = np.where(cok_tr, Xtr_r - mu, 0.0)
    sd = Xtr_i.std(0); sd[sd < 1e-8] = 1.0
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
    my = float(ytr.mean())
    in_folds = []
    for itr, ite in GroupKFold(3).split(Atr, ytr, gtr):
        Xi, Xe = Atr[itr], Atr[ite]
        myi = float(ytr[itr].mean())
        Ui, svi, Vti = np.linalg.svd(Xi, full_matrices=False)
        in_folds.append((Xe @ Vti.T, svi, Ui.T @ (ytr[itr] - myi), myi, ytr[ite]))
    best_a, best_s = float(alphas[len(alphas)//2]), -9.0
    for al in alphas:
        vals = [stats.pearsonr(XV @ ((s_/(s_*s_+al))*Uy) + mi, yv).statistic
                for XV, s_, Uy, mi, yv in in_folds if np.std(XV @ ((s_/(s_*s_+al))*Uy)) > 1e-9]
        sm = float(np.nanmean(vals)) if vals else -9.0
        if sm > best_s:
            best_s, best_a = sm, float(al)
    U, sv, Vt = np.linalg.svd(Atr, full_matrices=False)
    w = Vt.T @ ((sv / (sv*sv + best_a)) * (U.T @ (ytr - my)))
    return Ate @ w + my

def boot_3drug_diff(dict_A, dict_B, dict_Y, dict_ceil, groups, nb=2000, seed=42):
    drugs = ["Doxorubicin", "TFT", "Cisplatin"]
    vm = pd.notna(groups)
    gv = groups[vm].astype(int); ug = np.unique(gv)
    gix = [np.where(gv == g)[0] for g in ug]
    obs_a = []
    for dr in drugs:
        a, y = dict_A[dr][vm], dict_Y[dr][vm]
        m = np.isfinite(a) & np.isfinite(y)
        obs_a.append(100.0 * stats.pearsonr(a[m], y[m]).statistic / dict_ceil[dr])
    rng = np.random.default_rng(seed)
    b3 = np.empty(nb, np.float64)
    for bi in range(nb):
        ix = np.concatenate([gix[j] for j in rng.integers(0, len(ug), size=len(ug))])
        dv = []
        for dr in drugs:
            aa, yy = dict_A[dr][vm][ix], dict_Y[dr][vm][ix]
            m = np.isfinite(aa) & np.isfinite(yy)
            dv.append(100.0 * stats.pearsonr(aa[m], yy[m]).statistic / dict_ceil[dr])
        b3[bi] = np.mean(dv)
    lo, hi = np.percentile(b3, [2.5, 97.5])
    p_1s = float(np.mean(b3 <= 0.0))
    p_2s = float(min(1.0, 2.0 * min(np.mean(b3 <= 0.0), np.mean(b3 >= 0.0))))
    return float(np.mean(obs_a)), float(lo), float(hi), p_1s, p_2s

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
    return int(ok.sum()), float(obs), float(lo), float(hi), p_1s, p_2s

# ==============================================================================
# LOAD CORPUS & BUILD ALL TARGETS + SPLIT-HALF SPEARMAN-BROWN CEILINGS
# ==============================================================================
boot_1target = _v8pe.adapt_legacy_boot('boot_1target', boot_1target)

C = pd.read_pickle(P_CORPUS).reset_index(drop=True)
C["ORF_ID"] = cid(C["ORF_ID"])
C["NCBI"]   = cid(C["NCBI"])

BATCH_MAP = {"FdU":1,"Cisplatin":1,"TFT":1,"Paclitaxel":1,"EdU":1,
             "Doxorubicin":2,"5FU":2,"Carboplatin":2,"Bleomycin":2,
             "Etoposide":3,"MitomycinC":3,"Carmustine":3,
             "Irinotecan":4,"6MP":4,"Vinblastine":4,"TAS102":5}
CLASS_MAP = {"TAS102":"anti","FdU":"anti","5FU":"anti","TFT":"anti","EdU":"anti","6MP":"anti",
             "Cisplatin":"cross","Carboplatin":"cross","MitomycinC":"cross","Carmustine":"cross",
             "Doxorubicin":"sb","Etoposide":"sb","Bleomycin":"sb","Irinotecan":"sb",
             "Paclitaxel":"mt","Vinblastine":"mt"}
DRUGS_8 = ["TAS102", "Etoposide", "Doxorubicin", "FdU", "Carboplatin", "Cisplatin", "5FU", "MitomycinC"]

cov_4 = C[["loglen", "gc", "abund", "sil"]].values.astype(np.float64)
cov_3 = C[["loglen", "gc", "sil"]].values.astype(np.float64)
in_h  = (C["in_independent_HSR_test"].values == 1)
grp_all = C["paralog_cluster"].values
grp_sub = grp_all[in_h]
folds   = C["fold_5cv"].values
valid_cv = (folds >= 0) & np.isfinite(cov_4).all(1)
fold_splits = [(f_id, np.where(valid_cv & (folds != f_id))[0], np.where(valid_cv & (folds == f_id))[0]) for f_id in range(5)]

Y_hsr_bio = {k: C[f"test_HSR_bio_{k}"].values[in_h].astype(np.float64) for k in ["Doxorubicin","TFT","Cisplatin"]}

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

# `lyso_h`: exact construct-free LysoTracker score on HSR ORFs (`n=1,805` finite, `360` NaN)
lyso_h = resid_ols_1d(C["raw_lyso"].values, cov_4)[in_h]
lyso_meas = np.isfinite(lyso_h).astype(np.float64)
lyso_imp2 = np.column_stack([np.where(np.isfinite(lyso_h), lyso_h - np.nanmean(lyso_h), 0.0),
                             lyso_meas - lyso_meas.mean()])

def make_sb_ceil(sA, sB):
    ok = np.isfinite(sA) & np.isfinite(sB)
    r_ = float(stats.pearsonr(sA[ok], sB[ok]).statistic)
    return float(np.sqrt(max((2.0 * r_) / (1.0 + r_), 1e-4)))

Y_1c, C_1c = {}, {}
Y_2c, C_2c = {}, {}
Y_1c_PL_cc,  C_1c_PL_cc  = {}, {}
Y_2c_PL_cc,  C_2c_PL_cc  = {}, {}
Y_1c_PL_all, C_1c_PL_all = {}, {}
Y_2c_PL_all, C_2c_PL_all = {}, {}

for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
    b_dr = BATCH_MAP[dr]
    oth2 = [k for k in ["Doxorubicin", "TFT", "Cisplatin"] if k != dr]
    p_disj_h = resid_ols_1d(C[f"raw_prolif_disj_b{b_dr}"].values, cov_3)[in_h]

    # Non-PL (prolif + other drugs)
    C_1c[dr] = make_sb_ceil(resid_ols_1d(half_A[dr], np.column_stack([p_disj_h, 0.5*(half_A[oth2[0]]+half_A[oth2[1]])])),
                            resid_ols_1d(half_B[dr], np.column_stack([p_disj_h, 0.5*(half_B[oth2[0]]+half_B[oth2[1]])])))
    Y_1c[dr] = resid_ols_1d(Y_hsr_bio[dr], np.column_stack([p_disj_h, 0.5*(Y_hsr_bio[oth2[0]]+Y_hsr_bio[oth2[1]])]))

    C_2c[dr] = make_sb_ceil(resid_ols_1d(half_A[dr], np.column_stack([p_disj_h, half_A[oth2[0]], half_A[oth2[1]]])),
                            resid_ols_1d(half_B[dr], np.column_stack([p_disj_h, half_B[oth2[0]], half_B[oth2[1]]])))
    Y_2c[dr] = resid_ols_1d(Y_hsr_bio[dr], np.column_stack([p_disj_h, Y_hsr_bio[oth2[0]], Y_hsr_bio[oth2[1]]]))

    # PL Complete-Case (`n = 1,805` LysoTracker-measured ORFs, exact `lyso_h`)
    C_1c_PL_cc[dr] = make_sb_ceil(resid_ols_1d(half_A[dr], np.column_stack([p_disj_h, 0.5*(half_A[oth2[0]]+half_A[oth2[1]]), lyso_h])),
                                  resid_ols_1d(half_B[dr], np.column_stack([p_disj_h, 0.5*(half_B[oth2[0]]+half_B[oth2[1]]), lyso_h])))
    Y_1c_PL_cc[dr] = resid_ols_1d(Y_hsr_bio[dr], np.column_stack([p_disj_h, 0.5*(Y_hsr_bio[oth2[0]]+Y_hsr_bio[oth2[1]]), lyso_h]))

    C_2c_PL_cc[dr] = make_sb_ceil(resid_ols_1d(half_A[dr], np.column_stack([p_disj_h, half_A[oth2[0]], half_A[oth2[1]], lyso_h])),
                                  resid_ols_1d(half_B[dr], np.column_stack([p_disj_h, half_B[oth2[0]], half_B[oth2[1]], lyso_h])))
    Y_2c_PL_cc[dr] = resid_ols_1d(Y_hsr_bio[dr], np.column_stack([p_disj_h, Y_hsr_bio[oth2[0]], Y_hsr_bio[oth2[1]], lyso_h]))

    # PL Full `n = 2,165` (`lyso_imp0 + missing_ind`)
    C_1c_PL_all[dr] = make_sb_ceil(resid_ols_1d(half_A[dr], np.column_stack([p_disj_h, 0.5*(half_A[oth2[0]]+half_A[oth2[1]]), lyso_imp2])),
                                   resid_ols_1d(half_B[dr], np.column_stack([p_disj_h, 0.5*(half_B[oth2[0]]+half_B[oth2[1]]), lyso_imp2])))
    Y_1c_PL_all[dr] = resid_ols_1d(Y_hsr_bio[dr], np.column_stack([p_disj_h, 0.5*(Y_hsr_bio[oth2[0]]+Y_hsr_bio[oth2[1]]), lyso_imp2]))

    C_2c_PL_all[dr] = make_sb_ceil(resid_ols_1d(half_A[dr], np.column_stack([p_disj_h, half_A[oth2[0]], half_A[oth2[1]], lyso_imp2])),
                                   resid_ols_1d(half_B[dr], np.column_stack([p_disj_h, half_B[oth2[0]], half_B[oth2[1]], lyso_imp2])))
    Y_2c_PL_all[dr] = resid_ols_1d(Y_hsr_bio[dr], np.column_stack([p_disj_h, Y_hsr_bio[oth2[0]], Y_hsr_bio[oth2[1]], lyso_imp2]))

print("=" * 104)
print("FINAL SYMMETRIC LYSOTRACKER PATCH ON FROZEN TEST A (nb = 2,000 Paralog-Cluster Bootstrap)")
print("=" * 104)
print(f"  LysoTracker measured in HSR: {int(np.isfinite(lyso_h).sum())} / {len(lyso_h)} ORFs ({100*np.isfinite(lyso_h).mean():.1f}%)")
print("  SB Ceilings (1-col Non-PL)         :", {k: round(v, 4) for k, v in C_1c.items()})
print("  SB Ceilings (1-col + Lyso, n=1,805):", {k: round(v, 4) for k, v in C_1c_PL_cc.items()})
print("  SB Ceilings (1-col + Lyso, n=2,165):", {k: round(v, 4) for k, v in C_1c_PL_all.items()})

SPEC_MODELS = [
    "Prolif_disj",
    "M9_PL_disj",
    "M10_LOMO8",
    "M10b_LOMO16",
    "M11_LOMO16_PL",
    "M12_LODO8",
    "M13_LODO16",
    "M13b_16_PL",
]
PL_MODELS = {"M9_PL_disj", "M11_LOMO16_PL", "M13b_16_PL"}

_CACHE = {}
def solve_oof(cols_x, dc_mat, dc_tag, target_drug):
    key = (tuple(cols_x), dc_tag, target_drug)
    if key not in _CACHE:
        Xm_all = C[list(cols_x)].values
        y_raw_t = C[f"raw_eff_{target_drug}"].values
        oof_m = np.full(len(C), np.nan, np.float64)
        for _, tr, te in fold_splits:
            gtr = grp_all[tr].astype(int)
            y_tr_b, _ = fit_apply_resid_exact(y_raw_t[tr], y_raw_t[te], cov_4[tr], cov_4[te])
            Xtr_c, Xte_c = fit_apply_resid_exact(Xm_all[tr], Xm_all[te], dc_mat[tr], dc_mat[te])
            oof_m[te] = fit_predict_svd_ridge_f64(Xtr_c, y_tr_b, gtr, Xte_c)
        _CACHE[key] = oof_m
    return _CACHE[key]

MSPECS = {m: {} for m in SPEC_MODELS}
OOF_RAW = {m: {} for m in SPEC_MODELS}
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
        "M10b_LOMO16":   ([f"raw_eff_{k}" for k in lomo16], cov_4, "cov4"),
        "M11_LOMO16_PL": ([f"raw_eff_{k}" for k in lomo16] + [f"raw_prolif_disj_b{b_dr}", "raw_lyso"], cov_4, "cov4"),
        "M12_LODO8":     ([f"raw_eff_{k}" for k in lodo8], cov_4, "cov4"),
        "M13_LODO16":    ([f"raw_eff_{k}" for k in lodo16], cov_4, "cov4"),
        "M13b_16_PL":    ([f"raw_eff_{k}" for k in lodo16] + [f"raw_prolif_disj_b{b_dr}", "raw_lyso"], cov_4, "cov4"),
    }
    for m_nm, (cols_m, dc_m, dc_tag) in f_map.items():
        MSPECS[m_nm][dr] = (cols_m, dc_m, dc_tag)
        OOF_RAW[m_nm][dr] = solve_oof(cols_m, dc_m, dc_tag, dr)

# Build symmetric residualized predictions for:
#  1) `P_sym_1c_cc`  : Non-PL -> `[p_disj, 0.5*(aux0+aux1)]`; PL -> `[p_disj, 0.5*(aux0+aux1), lyso_h]` (exact symmetric FWL partial corr on n=1,805!)
#  2) `P_claude_1c`  : Claude's literal snippet (pred uses `[p_disj, 0.5*(aux0+aux1)]`, target uses `[..., lyso_h]`)
#  3) `P_sym_1c_all` : Full n=2,165 symmetric (`[p_disj, 0.5*(aux0+aux1), lyso_imp2]`)
#  4) `P_sym_2c_cc`  : 2-column sensitivity `[p_disj, aux0, aux1, lyso_h]`
P_sym_1c_cc, P_claude_1c, P_sym_1c_all, P_sym_2c_cc = ({m: {} for m in SPEC_MODELS} for _ in range(4))

for m_nm in SPEC_MODELS:
    for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
        b_dr = BATCH_MAP[dr]
        oth2 = [k for k in ["Doxorubicin", "TFT", "Cisplatin"] if k != dr]
        p_disj_h = resid_ols_1d(C[f"raw_prolif_disj_b{b_dr}"].values, cov_3)[in_h]
        pr_h = OOF_RAW[m_nm][dr][in_h]
        cols_dr, dc_dr, tag_dr = MSPECS[m_nm][dr]
        aux0 = solve_oof(cols_dr, dc_dr, tag_dr, oth2[0])[in_h]
        aux1 = solve_oof(cols_dr, dc_dr, tag_dr, oth2[1])[in_h]

        p_base_1c = resid_ols_1d(pr_h, np.column_stack([p_disj_h, 0.5*(aux0 + aux1)]))
        p_base_2c = resid_ols_1d(pr_h, np.column_stack([p_disj_h, aux0, aux1]))
        P_claude_1c[m_nm][dr] = p_base_1c

        if m_nm in PL_MODELS:
            P_sym_1c_cc[m_nm][dr]  = resid_ols_1d(pr_h, np.column_stack([p_disj_h, 0.5*(aux0 + aux1), lyso_h]))
            P_sym_1c_all[m_nm][dr] = resid_ols_1d(pr_h, np.column_stack([p_disj_h, 0.5*(aux0 + aux1), lyso_imp2]))
            P_sym_2c_cc[m_nm][dr]  = resid_ols_1d(pr_h, np.column_stack([p_disj_h, aux0, aux1, lyso_h]))
        else:
            P_sym_1c_cc[m_nm][dr]  = p_base_1c
            P_sym_1c_all[m_nm][dr] = p_base_1c
            P_sym_2c_cc[m_nm][dr]  = p_base_2c

OUT_DICT = {}
if os.path.exists(P_JSON_V2):
    with open(P_JSON_V2, "r", encoding="utf-8") as jf:
        OUT_DICT = json.load(jf)

def report_table(header, P_map, Y_base, C_base, Y_pl, C_pl, jkey, models_show=SPEC_MODELS):
    print(f"\n  {header}")
    print(f"  {'Model':15s} | {'n':>4s} | {'DOX [95% CI] (2s-p)':26s} | {'TFT [95% CI] (2s-p)':26s} | {'CDDP [95% CI] (2s-p)':26s} | {'3-Drug Mean [95% CI] (1s-p / 2s-p)':36s}")
    OUT_DICT[jkey] = {}
    for m_nm in models_show:
        Yd = Y_pl if m_nm in PL_MODELS else Y_base
        Cd = C_pl if m_nm in PL_MODELS else C_base
        rec = {}
        cells = []
        n_obs = 0
        for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
            n_u, obs, lo_d, hi_d, p1_d, p2_d = boot_1target(P_map[m_nm][dr], Yd[dr], Cd[dr], grp_sub, nb=2000, seed=11)
            n_obs = n_u
            rec[dr] = dict(n=n_u, pct=obs, ci95=[lo_d, hi_d], p_1sided=p1_d, p_2sided=p2_d)
            cells.append(f"{obs:+5.1f}% [{lo_d:+5.1f},{hi_d:+5.1f}] p={p2_d:.3f}")
        mn, lo_m, hi_m, p1_m, p2_m = boot_3drug_diff(P_map[m_nm], None, Yd, Cd, grp_sub, nb=2000, seed=42)
        rec["mean_3drug"] = dict(n=n_obs, pct=mn, ci95=[lo_m, hi_m], p_1sided=p1_m, p_2sided=p2_m)
        OUT_DICT[jkey][m_nm] = rec
        print(f"  {m_nm:15s} | {n_obs:4d} | {cells[0]:26s} | {cells[1]:26s} | {cells[2]:26s} | {mn:+6.2f}% [{lo_m:+6.2f}, {hi_m:+6.2f}] (1s={p1_m:.4f}/2s={p2_m:.4f})", flush=True)

# 1. Primary 1-Column Specification with STRICT Symmetric LysoTracker Residualization (Both Target & Pred)
report_table(
    "[PRIMARY 1-COL SYMMETRIC] Exact Symmetric Residualization (PL models residualize LysoTracker from BOTH Target & Pred, n=1,805):",
    P_sym_1c_cc, Y_1c, C_1c, Y_1c_PL_cc, C_1c_PL_cc, "test_A_primary_1col_symmetric_PL"
)

# 2. Claude's Literal Snippet Check (Target-only `lyso_h` residualization on PL models)
report_table(
    "[CHECK: CLAUDE LITERAL SNIPPET] Target/Ceiling residualized on `lyso_h`, Pred residualized on `[p_disj, aux_oth]` (PL models only):",
    P_claude_1c, Y_1c, C_1c, Y_1c_PL_cc, C_1c_PL_cc, "test_A_claude_literal_PL",
    models_show=["M9_PL_disj", "M11_LOMO16_PL", "M13b_16_PL"]
)

# 3. Full n=2,165 Imputed+Indicator LysoTracker Check
report_table(
    "[CHECK: FULL n=2,165 WITH MISSINGNESS INDICATOR] Symmetric `[lyso_imp0, is_measured]` removed from BOTH Target & Pred (PL models):",
    P_sym_1c_all, Y_1c, C_1c, Y_1c_PL_all, C_1c_PL_all, "test_A_full2165_indicator_PL",
    models_show=["M9_PL_disj", "M11_LOMO16_PL", "M13b_16_PL"]
)

# 4. 2-Column Sensitivity Specification (`[oth0, oth1]` + Symmetric `lyso_h`)
report_table(
    "[SENSITIVITY 2-COL SYMMETRIC] Separate `[oth0, oth1]` Regressors + Symmetric `lyso_h` on PL Models (for ED Fig. 4):",
    P_sym_2c_cc, Y_2c, C_2c, Y_2c_PL_cc, C_2c_PL_cc, "test_A_sensitivity_2col_symmetric_PL"
)

with open(P_JSON_V3, "w", encoding="utf-8") as jf:
    json.dump(OUT_DICT, jf, indent=2)
print(f"\n[FINAL SYMMETRIC LYSOTRACKER PATCH COMPLETED IN {time.time()-T0:.1f}s -> {P_JSON_V3}]")
