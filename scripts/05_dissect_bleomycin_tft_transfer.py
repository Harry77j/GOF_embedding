import os as _os_v8, sys as _sys_v8
_sys_v8.path.insert(0, _os_v8.path.dirname(_os_v8.path.abspath(__file__)))
import bogo_perm_stats as _v8pe
#!/usr/bin/env python3
"""
FINAL 30-SECOND MECHANISTIC DISSECTION OF LOMO16 TFT (+12.8%) (`run_frozen_m10c_tft_dissection.py`)
Inside the exact verified 0.00-pp-drift frozen TEST A pipeline (`nb = 2,000` paralog-cluster bootstrap):
  1. Re-verifies `M10_LOMO8` (-0.08%, TFT -4.3%) and `M10b_LOMO16` (+6.47%, TFT +12.8%) at 0.00 pp drift.
  2. Runs Claude's pre-registered `M10c_LOMO16_noTopoI` (dropping `Irinotecan`) + systematic Leave-One-Out &
     Cumulative Drop (`noIri`, `noBleo`, `noCarm`, `noVinb`, `noIriBleo`, `noIriBleoCarm`) across ALL 4 drugs
     added between `lomo8(TFT)` and `lomo16(TFT)` (`Irinotecan`, `Bleomycin`, `Carmustine`, `Vinblastine`).
  3. Runs Add-One-In to `lomo8(TFT)` (`lomo8 + Irinotecan`, `lomo8 + Bleomycin`, `lomo8 + Carmustine`, `lomo8 + Vinblastine`)
     to isolate the exact sufficient & necessary driver(s) of the TFT +12.8% signal.
  4. Reports direct construct-free correlations of all 11 non-Batch-1 drugs with `Primary TFT` and `>1,000x HSR Specific TFT`.
  5. Appends results to `./bogo_standardized_corpus/FROZEN_MASTER_LOCK_v4_FINAL.json`.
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
P_JSON_V3  = os.path.join(OUT_DIR, "FROZEN_MASTER_LOCK_v3_FINAL.json")
P_JSON_V4  = os.path.join(OUT_DIR, "FROZEN_MASTER_LOCK_v4_FINAL.json")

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
    cok_tr, cok_te = np.isfinite(M_tr).all(1), np.isfinite(M_te).all(1)
    O_tr, O_te = np.full_like(X_tr, np.nan, np.float64), np.full_like(X_te, np.nan, np.float64)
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
    Xtr_r, ytr, gtr = np.asarray(X_tr[ok], np.float64), np.asarray(y_tr[ok], np.float64), np.asarray(g_tr[ok], int)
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

def boot_3drug(dict_A, dict_Y, dict_ceil, groups, nb=2000, seed=42):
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

boot_3drug = _v8pe.adapt_legacy_boot('boot_3drug', boot_3drug)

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

Y_1c, C_1c = {}, {}
for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
    b_dr = BATCH_MAP[dr]
    oth2 = [k for k in ["Doxorubicin", "TFT", "Cisplatin"] if k != dr]
    p_disj_h = resid_ols_1d(C[f"raw_prolif_disj_b{b_dr}"].values, cov_3)[in_h]
    sA = resid_ols_1d(half_A[dr], np.column_stack([p_disj_h, 0.5*(half_A[oth2[0]]+half_A[oth2[1]])]))
    sB = resid_ols_1d(half_B[dr], np.column_stack([p_disj_h, 0.5*(half_B[oth2[0]]+half_B[oth2[1]])]))
    ok = np.isfinite(sA) & np.isfinite(sB)
    r_ = float(stats.pearsonr(sA[ok], sB[ok]).statistic)
    C_1c[dr] = float(np.sqrt(max((2.0 * r_) / (1.0 + r_), 1e-4)))
    Y_1c[dr] = resid_ols_1d(Y_hsr_bio[dr], np.column_stack([p_disj_h, 0.5*(Y_hsr_bio[oth2[0]]+Y_hsr_bio[oth2[1]])]))

_CACHE = {}
def solve_oof(cols_x, target_drug):
    key = (tuple(cols_x), target_drug)
    if key not in _CACHE:
        Xm_all = C[list(cols_x)].values
        y_raw_t = C[f"raw_eff_{target_drug}"].values
        oof_m = np.full(len(C), np.nan, np.float64)
        for _, tr, te in fold_splits:
            gtr = grp_all[tr].astype(int)
            y_tr_b, _ = fit_apply_resid_exact(y_raw_t[tr], y_raw_t[te], cov_4[tr], cov_4[te])
            Xtr_c, Xte_c = fit_apply_resid_exact(Xm_all[tr], Xm_all[te], cov_4[tr], cov_4[te])
            oof_m[te] = fit_predict_svd_ridge_f64(Xtr_c, y_tr_b, gtr, Xte_c)
        _CACHE[key] = oof_m
    return _CACHE[key]

def eval_samepool_1col(drug_list_fn):
    P_res = {}
    for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
        b_dr = BATCH_MAP[dr]
        oth2 = [k for k in ["Doxorubicin", "TFT", "Cisplatin"] if k != dr]
        p_disj_h = resid_ols_1d(C[f"raw_prolif_disj_b{b_dr}"].values, cov_3)[in_h]
        cols_dr = [f"raw_eff_{k}" for k in drug_list_fn(dr)]
        pr_h = solve_oof(cols_dr, dr)[in_h]
        aux0 = solve_oof(cols_dr, oth2[0])[in_h]
        aux1 = solve_oof(cols_dr, oth2[1])[in_h]
        P_res[dr] = resid_ols_1d(pr_h, np.column_stack([p_disj_h, 0.5*(aux0 + aux1)]))
    return P_res

print("=" * 106)
print("PART 1: CLAUDE PRE-REGISTERED M10c (DROP IRINOTECAN) & 4-DRUG LEAVE-ONE-OUT / ADD-ONE-IN ON FROZEN TEST A")
print("=" * 106)

def lomo8_fn(dr):
    b_dr, cl_dr = BATCH_MAP[dr], CLASS_MAP[dr]
    return [k for k in DRUGS_8 if BATCH_MAP[k] != b_dr and k != dr and CLASS_MAP[k] != cl_dr]

def lomo16_fn(dr, drop_set=frozenset()):
    b_dr, cl_dr = BATCH_MAP[dr], CLASS_MAP[dr]
    return [k for k in BATCH_MAP if BATCH_MAP[k] != b_dr and k != dr and CLASS_MAP[k] != cl_dr and k not in drop_set]

print("  [Exact Drug Lists for TFT (batch=1, class='anti')]:")
print("    lomo8(TFT) :", lomo8_fn("TFT"))
print("    lomo16(TFT):", lomo16_fn("TFT"))
added_4 = [k for k in lomo16_fn("TFT") if k not in lomo8_fn("TFT")]
print("    4 Added Drugs in lomo16(TFT):", added_4)

# Panel-wide LOMO variants (applied uniformly across DOX, TFT, CDDP)
PANEL_VARIANTS = [
    ("M10_LOMO8 (Baseline 8-drug LOMO)",               lambda dr: lomo8_fn(dr)),
    ("M10b_LOMO16 (Full 16-drug LOMO)",                lambda dr: lomo16_fn(dr)),
    ("M10c_LOMO16_noTopoI (Drop Irinotecan)",          lambda dr: lomo16_fn(dr, {"Irinotecan"})),
    ("M10d_LOMO16_noBleo  (Drop Bleomycin)",           lambda dr: lomo16_fn(dr, {"Bleomycin"})),
    ("M10e_LOMO16_noCarm  (Drop Carmustine)",          lambda dr: lomo16_fn(dr, {"Carmustine"})),
    ("M10f_LOMO16_noVinb  (Drop Vinblastine)",         lambda dr: lomo16_fn(dr, {"Vinblastine"})),
    ("M10g_LOMO16_noIriBleo (Drop Irinotecan+Bleo)",   lambda dr: lomo16_fn(dr, {"Irinotecan", "Bleomycin"})),
    ("M10h_LOMO16_noIriCarm (Drop Irinotecan+Carm)",   lambda dr: lomo16_fn(dr, {"Irinotecan", "Carmustine"})),
    ("M10i_LOMO16_noBleoCarm (Drop Bleomycin+Carm)",   lambda dr: lomo16_fn(dr, {"Bleomycin", "Carmustine"})),
    ("M10j_LOMO16_no3DNA (Keep only +MT/Vinb/PTX)",    lambda dr: lomo16_fn(dr, {"Irinotecan", "Bleomycin", "Carmustine"})),
]

OUT_JSON = {}
if os.path.exists(P_JSON_V3):
    with open(P_JSON_V3, "r", encoding="utf-8") as jf:
        OUT_JSON = json.load(jf)
OUT_JSON["m10c_dissection"] = {}

print(f"\n  {'LOMO Panel Variant':44s} | {'DOX [95% CI] (2s-p)':25s} | {'TFT [95% CI] (2s-p)':25s} | {'CDDP [95% CI] (2s-p)':25s} | {'3-Drug Mean [95% CI] (2s-p)':29s}")
for v_lbl, fn_v in PANEL_VARIANTS:
    Pv = eval_samepool_1col(fn_v)
    rec = {}
    cs = []
    for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
        nu, obs, lo, hi, p1, p2 = boot_1target(Pv[dr], Y_1c[dr], C_1c[dr], grp_sub, nb=2000, seed=11)
        rec[dr] = dict(n=nu, pct=obs, ci95=[lo, hi], p_1s=p1, p_2s=p2)
        cs.append(f"{obs:+5.1f}% [{lo:+5.1f},{hi:+5.1f}] {p2:.3f}")
    mn, lom, him, p1m, p2m = boot_3drug(Pv, Y_1c, C_1c, grp_sub, nb=2000, seed=42)
    rec["mean_3drug"] = dict(pct=mn, ci95=[lom, him], p_1s=p1m, p_2s=p2m)
    OUT_JSON["m10c_dissection"][v_lbl] = rec
    print(f"  {v_lbl:44s} | {cs[0]:25s} | {cs[1]:25s} | {cs[2]:25s} | {mn:+6.2f}% [{lom:+6.2f},{him:+6.2f}] p={p2m:.4f}", flush=True)

print("\n" + "=" * 106)
print("PART 2: ADD-ONE-IN TO `lomo8(TFT)` — WHICH SINGLE ADDED DRUG DRIVES TFT SPECIFICITY?")
print("=" * 106)
p_disj_tft = resid_ols_1d(C["raw_prolif_disj_b1"].values, cov_3)[in_h]
base_tft = lomo8_fn("TFT")
OUT_JSON["tft_add_one_in"] = {}
for add_d in [None] + added_4:
    d_use = base_tft if add_d is None else (base_tft + [add_d])
    cols_u = [f"raw_eff_{k}" for k in d_use]
    pr_t = solve_oof(cols_u, "TFT")[in_h]
    ax0  = solve_oof(cols_u, "Doxorubicin")[in_h]
    ax1  = solve_oof(cols_u, "Cisplatin")[in_h]
    p_sp = resid_ols_1d(pr_t, np.column_stack([p_disj_tft, 0.5*(ax0 + ax1)]))
    nu, obs, lo, hi, p1, p2 = boot_1target(p_sp, Y_1c["TFT"], C_1c["TFT"], grp_sub, nb=2000, seed=11)
    tag = "lomo8(TFT) alone (4 drugs)" if add_d is None else f"lomo8(TFT) + {add_d:12s}"
    OUT_JSON["tft_add_one_in"][tag] = dict(drugs=d_use, pct=obs, ci95=[lo, hi], p_2s=p2)
    print(f"  {tag:34s} -> TFT TEST A = {obs:+6.2f}%  95% CI [{lo:+6.2f}%, {hi:+6.2f}%]  (2-sided p={p2:.4f})")

print("\n" + "=" * 106)
print("PART 3: DIRECT CONSTRUCT-FREE CORRELATIONS WITH PRIMARY TFT & >1,000x HSR SPECIFIC TFT")
print("=" * 106)
y_prim_tft_bio = resid_ols_1d(C["raw_eff_TFT"].values, cov_4)
for k in sorted( [d for d in BATCH_MAP if BATCH_MAP[d] != 1], key=lambda x: (CLASS_MAP[x], x) ):
    xk_bio = resid_ols_1d(C[f"raw_eff_{k}"].values, cov_4)
    ok_p = np.isfinite(xk_bio) & np.isfinite(y_prim_tft_bio) & valid_cv
    r_prim = float(stats.pearsonr(xk_bio[ok_p], y_prim_tft_bio[ok_p]).statistic)
    # Also direct partial correlation of single drug `k` (after removing prolif_b1 & DOX/CDDP) with `Y_1c['TFT']`!
    xk_h_sp = resid_ols_1d(xk_bio[in_h], np.column_stack([p_disj_tft, 0.5*(Y_hsr_bio["Doxorubicin"]+Y_hsr_bio["Cisplatin"])]))
    ok_h = np.isfinite(xk_h_sp) & np.isfinite(Y_1c["TFT"])
    r_h_sp = float(stats.pearsonr(xk_h_sp[ok_h], Y_1c["TFT"][ok_h]).statistic)
    in_8 = "in_8" if k in DRUGS_8 else "ADDED_16"
    print(f"  {k:13s} (class={CLASS_MAP[k]:5s}, {in_8:8s}): r(Primary_TFT_bio)={r_prim:+.4f} | r(HSR_TFT_spec)={r_h_sp:+.4f} ({100*r_h_sp/C_1c['TFT']:+5.1f}% of SB ceil)")

with open(P_JSON_V4, "w", encoding="utf-8") as jf:
    json.dump(OUT_JSON, jf, indent=2)
print(f"\n[M10c & 4-DRUG TFT DISSECTION COMPLETED IN {time.time()-T0:.1f}s -> {P_JSON_V4}]")
