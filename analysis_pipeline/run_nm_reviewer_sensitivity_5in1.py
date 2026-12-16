#!/usr/bin/env python3
import os, re, glob, time
import numpy as np
import pandas as pd
from scipy import stats

T0 = time.time()
BASE_AI   = os.environ.get("BOGO_BASE_DIR", ".")
CORP_DIR  = os.environ.get("BOGO_CORP_DIR", os.path.join(BASE_AI, "bogo_standardized_corpus"))
P_CORPUS  = os.environ.get("BOGO_CORPUS_PKL", os.path.join(CORP_DIR, "BOGO_FullORFeome_Standardized_Corpus_v1.pkl"))
P_ESM2    = os.environ.get("BOGO_ESM2_NPZ", os.path.join(BASE_AI, "esm2_out", "esm2_emb.npz"))
P_HSR_REP = os.environ.get(
    "BOGO_HSR_REP_XLSX",
    "./external_data/DATA1/kimlab_gdrive/KBJ/20241121_백업/2.Work/결과값/Bioinformatic/Harry/High Saturation Retesting/RQ024918_all_meanFC_allpval.xlsx",
)
P_NORMAN  = os.environ.get("BOGO_NORMAN_H5AD", "./external_data/scperturb/NormanWeissman2019_filtered.h5ad")
P_REPLOG  = os.environ.get("BOGO_REPLOGLE_H5AD", "./external_data/scperturb/ReplogleWeissman2022_K562_gwps.h5ad")
OUT_XLSX  = os.environ.get("BOGO_AUDIT7_OUT", os.path.join(CORP_DIR, "supplementary_data_v6", "Supplementary_Data_7_Reviewer_Robustness_Audits.xlsx"))
os.makedirs(os.path.dirname(OUT_XLSX), exist_ok=True)

_orig_sd = pd.StringDtype.__init__
def _compat_sd(self, storage=None, *a, **kw):
    return _orig_sd(self, storage=storage)
pd.StringDtype.__init__ = _compat_sd
try:
    from pandas.core.arrays.string_ import StringDtype as _SDC
    _SDC.__init__ = _compat_sd
except Exception:
    pass

C = pd.read_pickle(P_CORPUS).reset_index(drop=True)
print(f"[Loaded BOGO-Std-v1] shape={C.shape} ({time.time()-T0:.1f}s)")


def load_esm2_schema_agnostic(npz_path, corpus_df):
    assert os.path.exists(npz_path), f"Missing ESM-2 npz: {npz_path}"
    z = np.load(npz_path, allow_pickle=True)
    files = list(z.files)
    mat_key = next((k for k in files if z[k].ndim == 2), None)
    tid_key = next((k for k in files if k != mat_key and z[k].ndim == 1 and np.issubdtype(z[k].dtype, np.number) and "tok" in k.lower()), None)
    id_key  = next((k for k in files if k not in (mat_key, tid_key) and z[k].ndim == 1 and not np.issubdtype(z[k].dtype, np.floating)), None)
    if id_key is None:
        id_key = next((k for k in files if k != mat_key and z[k].ndim == 1), None)
    assert mat_key is not None and id_key is not None, f"Unrecognized npz keys: {files}"

    E_mat = np.asarray(z[mat_key], np.float64)
    raw_ids = [str(x).strip() for x in z[id_key]]
    print(f"[ESM-2 Archive] keys={files} -> id_key='{id_key}' ({len(raw_ids)}), mat_key='{mat_key}' {E_mat.shape} | sample_id='{raw_ids[0]}'")

    oid_to_row, sym_to_vec = {}, {}
    for idx, s in enumerate(raw_ids):
        s_clean = re.sub(r"\.0$", "", s)
        oid_to_row.setdefault(s_clean, idx)
        if "_" in s:
            parts = s.split("_")
            oid_to_row.setdefault(re.sub(r"\.0$", "", parts[0].strip()), idx)
            psym = parts[-1].strip().upper()
            if psym:
                sym_to_vec.setdefault(psym, E_mat[idx])
        else:
            sym_to_vec.setdefault(s.upper(), E_mat[idx])

    c_oids = corpus_df["ORF_ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).values
    c_syms = corpus_df["Gene_Symbol"].astype(str).str.strip().str.upper().values
    X_aligned = np.full((len(corpus_df), E_mat.shape[1]), np.nan, np.float64)
    matched = 0
    for i, (oid, sym) in enumerate(zip(c_oids, c_syms)):
        if oid in oid_to_row:
            vec = E_mat[oid_to_row[oid]]
            X_aligned[i] = vec
            matched += 1
            if sym:
                sym_to_vec.setdefault(sym, vec)
        elif sym in sym_to_vec:
            X_aligned[i] = sym_to_vec[sym]
            matched += 1

    for extra_npz in sorted(glob.glob(os.path.join(BASE_AI, "**", "*esm2*.npz"), recursive=True)):
        if os.path.abspath(extra_npz) == os.path.abspath(npz_path):
            continue
        try:
            ze = np.load(extra_npz, allow_pickle=True)
            mk = next((k for k in ze.files if ze[k].ndim == 2 and ze[k].shape[1] == E_mat.shape[1]), None)
            ik = next((k for k in ze.files if k != mk and ze[k].ndim == 1 and not np.issubdtype(ze[k].dtype, np.floating)), None)
            if mk and ik:
                Em2 = np.asarray(ze[mk], np.float64)
                for j, gs in enumerate(ze[ik]):
                    g_str = str(gs).strip()
                    sym_to_vec.setdefault(g_str.split("_")[-1].upper() if "_" in g_str else g_str.upper(), Em2[j])
        except Exception:
            pass

    print(f"[ESM-2 Alignment] Matched {matched:,} / {len(corpus_df):,} BOGO-Std-v1 ORFs ({100.0*matched/len(corpus_df):.2f}%) | unique gene symbols={len(sym_to_vec):,}")
    assert matched == len(corpus_df), f"Expected 100% ESM-2 match, got {matched}/{len(corpus_df)}"
    return X_aligned, sym_to_vec


def resid_fit_apply(Y_tr, Xc_tr, Y_te, Xc_te):
    if Xc_tr is None or Xc_tr.shape[1] == 0:
        return Y_tr.copy(), Y_te.copy()
    Y_tr = np.asarray(Y_tr, np.float64); Y_te = np.asarray(Y_te, np.float64)
    one_d = (Y_tr.ndim == 1)
    if one_d:
        Y_tr = Y_tr[:, None]; Y_te = Y_te[:, None]
    O_tr = np.full_like(Y_tr, np.nan); O_te = np.full_like(Y_te, np.nan)
    M_tr = np.column_stack([np.ones(len(Xc_tr)), Xc_tr]); M_te = np.column_stack([np.ones(len(Xc_te)), Xc_te])
    ok_x_tr = np.isfinite(M_tr).all(1); ok_x_te = np.isfinite(M_te).all(1)
    for j in range(Y_tr.shape[1]):
        ok = ok_x_tr & np.isfinite(Y_tr[:, j])
        if ok.sum() > M_tr.shape[1] + 5:
            b, *_ = np.linalg.lstsq(M_tr[ok], Y_tr[ok, j], rcond=None)
            O_tr[ok, j] = Y_tr[ok, j] - M_tr[ok] @ b
            ok2 = ok_x_te & np.isfinite(Y_te[:, j])
            O_te[ok2, j] = Y_te[ok2, j] - M_te[ok2] @ b
    return (O_tr[:, 0], O_te[:, 0]) if one_d else (O_tr, O_te)


def svd_ridge_cv(X_tr, y_tr, g_tr, X_te, alphas=np.logspace(-0.5, 5.0, 16)):
    ok = np.isfinite(y_tr)
    X_tr, y_tr, g_tr = X_tr[ok], y_tr[ok], g_tr[ok]
    mu = np.nanmean(X_tr, 0); sd = np.nanstd(X_tr, 0); sd[sd < 1e-8] = 1.0
    Xtr = np.nan_to_num((X_tr - mu) / sd, 0.0); Xte = np.nan_to_num((X_te - mu) / sd, 0.0)
    ym = y_tr.mean(); yc = y_tr - ym
    ug = pd.Series(g_tr).unique()
    inn = np.array([{g: i % 3 for i, g in enumerate(ug)}[g] for g in g_tr])
    errs = np.zeros(len(alphas))
    for fi in range(3):
        m = (inn != fi)
        U, s, Vt = np.linalg.svd(Xtr[m], full_matrices=False)
        uty = U.T @ yc[m]
        for ai, a in enumerate(alphas):
            w = Vt.T @ ((s / (s * s + a)) * uty)
            errs[ai] += np.mean((yc[~m] - Xtr[~m] @ w) ** 2)
    best_a = alphas[int(np.argmin(errs))]
    U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
    w = Vt.T @ ((s / (s * s + best_a)) * (U.T @ yc))
    return Xte @ w + ym


X_esm, sym_to_esm_vec = load_esm2_schema_agnostic(P_ESM2, C)
c_oids = C["ORF_ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).values

DRUG_CEILS = [("Doxorubicin", 0.749, 2), ("TFT", 0.935, 1), ("Cisplatin", 0.943, 1)]
ALL_16 = ["FdU", "Cisplatin", "TFT", "Paclitaxel", "EdU", "Doxorubicin", "5FU", "Carboplatin",
          "Bleomycin", "Etoposide", "MitomycinC", "Carmustine", "Irinotecan", "6MP", "Vinblastine", "TAS102"]
BATCH_MAP = {"FdU": 1, "Cisplatin": 1, "TFT": 1, "Paclitaxel": 1, "EdU": 1,
             "Doxorubicin": 2, "5FU": 2, "Carboplatin": 2, "Bleomycin": 2,
             "Etoposide": 3, "MitomycinC": 3, "Carmustine": 3,
             "Irinotecan": 4, "6MP": 4, "Vinblastine": 4, "TAS102": 5}
KIN_COLS = ["raw_kin_T15_vs_T3", "raw_kin_T3_vs_D3", "raw_kin_RQ023325_T15_vs_D3"]

hsr_mask = (C["in_independent_HSR_test"] == 1).values
folds = C["fold_5cv"].values
clusts = C["paralog_cluster"].values
hsr_idx = np.where(hsr_mask)[0]
rng = np.random.default_rng(42)


def eval_esm2_config(task_mode="all21", cov_cols=("loglen", "gc", "abund", "sil")):
    preds_bio = {d: np.full(len(C), np.nan) for d, _, _ in DRUG_CEILS}
    Xc_all = C[list(cov_cols)].values.astype(np.float64) if len(cov_cols) else np.empty((len(C), 0))
    ec_list = [c for c in cov_cols if c in ("loglen", "gc")]
    Xe_cov = C[ec_list].values.astype(np.float64) if len(ec_list) else np.empty((len(C), 0))

    for fd in range(5):
        tr = (folds != fd) & np.isfinite(folds); te = (folds == fd)
        Xe_tr, Xe_te = resid_fit_apply(X_esm[tr], Xe_cov[tr], X_esm[te], Xe_cov[te])
        for dr, ceil_h, b_focal in DRUG_CEILS:
            y_raw_tr = C.loc[tr, f"raw_eff_{dr}"].values.astype(np.float64)
            y_raw_te = C.loc[te, f"raw_eff_{dr}"].values.astype(np.float64)
            z_s_tr, _ = resid_fit_apply(y_raw_tr, Xc_all[tr], y_raw_te, Xc_all[te])

            t_cols = []
            if task_mode in ("all21", "no_prolif", "no_kin", "no_lyso"):
                t_cols += [f"raw_eff_{d2}" for d2 in ALL_16 if BATCH_MAP[d2] != b_focal]
            if task_mode in ("all21", "no_drugs", "no_kin", "no_lyso"):
                t_cols += [f"raw_prolif_disj_b{b_focal}"]
            if task_mode in ("all21", "no_drugs", "no_prolif", "no_lyso"):
                t_cols += [c for c in KIN_COLS if c in C.columns]
            if task_mode in ("all21", "no_drugs", "no_prolif", "no_kin") and "raw_lyso" in C.columns:
                t_cols += ["raw_lyso"]

            if len(t_cols) == 0 or task_mode == "single_task":
                y_dist = z_s_tr
            else:
                T_raw_tr = C.loc[tr, t_cols].values.astype(np.float64)
                T_res_tr, _ = resid_fit_apply(T_raw_tr, Xc_all[tr], T_raw_tr[:2], Xc_all[tr][:2])
                T_feat = np.hstack([np.nan_to_num(T_res_tr, 0.0), np.isfinite(T_res_tr).astype(np.float64)])
                z_teach = np.full(tr.sum(), np.nan)
                ug = pd.Series(clusts[tr]).unique()
                f3 = np.array([{g: i % 3 for i, g in enumerate(ug)}[g] for g in clusts[tr]])
                for i3 in range(3):
                    m3 = (f3 != i3)
                    z_teach[~m3] = svd_ridge_cv(T_feat[m3], z_s_tr[m3], clusts[tr][m3], T_feat[~m3])
                ok_b = np.isfinite(z_s_tr) & np.isfinite(z_teach)
                y_dist = np.where(ok_b, 0.45 * z_s_tr + 0.55 * z_teach, z_s_tr)

            preds_bio[dr][te] = svd_ridge_cv(Xe_tr, y_dist, clusts[tr], Xe_te)
    return preds_bio


p_full = eval_esm2_config("all21", ("loglen", "gc", "abund", "sil"))
u_cl = pd.Series(clusts[hsr_idx]).unique()
cl_to_pos = {c: np.where(clusts[hsr_idx] == c)[0] for c in u_cl}

enr_rows = []
for q_pct, q_frac in [("Top-5%", 0.05), ("Top-10%", 0.10)]:
    for dr, ceil_h, _ in DRUG_CEILS:
        yt = C.loc[hsr_idx, f"test_HSR_bio_{dr}"].values.astype(np.float64)
        yp = p_full[dr][hsr_idx]
        ok = np.isfinite(yt) & np.isfinite(yp)
        n_ok = int(ok.sum()); k_tail = int(np.floor(q_frac * n_ok))
        yt_ok, yp_ok = yt[ok], yp[ok]
        hits = (len(set(np.argsort(yt_ok)[-k_tail:]) & set(np.argsort(yp_ok)[-k_tail:])) +
                len(set(np.argsort(yt_ok)[:k_tail]) & set(np.argsort(yp_ok)[:k_tail])))
        tot_sel = 2 * k_tail; exp_h = tot_sel * q_frac; fe = hits / exp_h
        b_fes = []
        for _ in range(2000):
            dc = rng.choice(u_cl, size=len(u_cl), replace=True)
            bp = np.concatenate([cl_to_pos[c] for c in dc])
            yt_b, yp_b = yt[bp], yp[bp]
            ok_b = np.isfinite(yt_b) & np.isfinite(yp_b)
            yt_b, yp_b = yt_b[ok_b], yp_b[ok_b]
            kb = max(1, int(np.floor(q_frac * len(yt_b))))
            hb = (len(set(np.argsort(yt_b)[-kb:]) & set(np.argsort(yp_b)[-kb:])) +
                  len(set(np.argsort(yt_b)[:kb]) & set(np.argsort(yp_b)[:kb])))
            b_fes.append(hb / (2 * kb * q_frac))
        lo, hi = np.percentile(b_fes, [2.5, 97.5])
        enr_rows.append([q_pct, dr, n_ok, hits, tot_sel, round(exp_h, 1), fe, lo, hi, float(np.mean(np.array(b_fes) <= 1.0))])

df_audit2 = pd.DataFrame(enr_rows, columns=[
    "Quantile_Tail", "HSR_Drug", "Valid_ORFs_n", "True_Hits_Captured", "Total_Selected_2Tail",
    "Random_Expected_Hits", "Fold_Enrichment", "CI95_Low", "CI95_High", "OneSided_Bootstrap_P"
])
print("\n[Audit 2: Per-Drug Directional Hit Enrichment]\n", df_audit2.to_string(index=False))

abl_rows = []
for lbl, mode in [
    ("Full BOGO-Std-v1 (All 21 Tasks)", "all21"),
    ("Drop Non-Focal Drugs (Keep Prolif + Kinetics + Lyso)", "no_drugs"),
    ("Drop Basal Proliferation (Keep Drugs + Kinetics + Lyso)", "no_prolif"),
    ("Drop Longitudinal Kinetics (Keep Drugs + Prolif + Lyso)", "no_kin"),
    ("Drop LysoTracker FACS (Keep Drugs + Prolif + Kinetics)", "no_lyso"),
    ("Single-Task De-confounded Only (0 Teacher Tasks)", "single_task"),
]:
    pm = p_full if mode == "all21" else eval_esm2_config(mode, ("loglen", "gc", "abund", "sil"))
    b_sc, r_sc = [], []
    for dr, ceil_h, _ in DRUG_CEILS:
        yb = C.loc[hsr_idx, f"test_HSR_bio_{dr}"].values.astype(np.float64)
        yr = C.loc[hsr_idx, f"test_HSR_raw_{dr}"].values.astype(np.float64)
        yp = pm[dr][hsr_idx]
        okb = np.isfinite(yb) & np.isfinite(yp); okr = np.isfinite(yr) & np.isfinite(yp)
        b_sc.append(100.0 * np.corrcoef(yb[okb], yp[okb])[0, 1] / ceil_h)
        r_sc.append(100.0 * np.corrcoef(yr[okr], yp[okr])[0, 1] / ceil_h)
    abl_rows.append([lbl, b_sc[0], b_sc[1], b_sc[2], np.mean(b_sc), np.mean(r_sc)])

df_audit4 = pd.DataFrame(abl_rows, columns=[
    "PostTraining_Task_Set", "BioHSR_DOX_Pct", "BioHSR_TFT_Pct", "BioHSR_CDDP_Pct", "BioHSR_3Drug_Mean_Pct", "RawHSR_3Drug_Mean_Pct"
])
print("\n[Audit 4: Leave-One-Task-Family-Out Post-Training Ablation]\n", df_audit4.to_string(index=False))

cov_rows = []
for lbl, cset in [
    ("0 Covariates (Uncurated Raw Supervision)", ()),
    ("1 Covariate: Coding Length Only (loglen)", ("loglen",)),
    ("2 Covariates: Length + GC Content", ("loglen", "gc")),
    ("3 Covariates: Length + GC + Pool Abundance", ("loglen", "gc", "abund")),
    ("4 Covariates: Full BOGO-Std-v1 (+ Silencing)", ("loglen", "gc", "abund", "sil")),
]:
    pm = p_full if len(cset) == 4 else eval_esm2_config("all21", cset)
    b_sc, r_sc = [], []
    for dr, ceil_h, _ in DRUG_CEILS:
        yb = C.loc[hsr_idx, f"test_HSR_bio_{dr}"].values.astype(np.float64)
        yr = C.loc[hsr_idx, f"test_HSR_raw_{dr}"].values.astype(np.float64)
        yp = pm[dr][hsr_idx]
        okb = np.isfinite(yb) & np.isfinite(yp); okr = np.isfinite(yr) & np.isfinite(yp)
        b_sc.append(100.0 * np.corrcoef(yb[okb], yp[okb])[0, 1] / ceil_h)
        r_sc.append(100.0 * np.corrcoef(yr[okr], yp[okr])[0, 1] / ceil_h)
    cov_rows.append([lbl, np.mean(r_sc), np.mean(b_sc), b_sc[0], b_sc[1], b_sc[2]])

df_audit5 = pd.DataFrame(cov_rows, columns=[
    "Construct_Covariate_Specification", "RawHSR_3Drug_Mean_Pct", "BioHSR_3Drug_Mean_Pct", "BioHSR_DOX_Pct", "BioHSR_TFT_Pct", "BioHSR_CDDP_Pct"
])
print("\n[Audit 5: Construct Covariate Sensitivity]\n", df_audit5.to_string(index=False))

df_audit1 = pd.DataFrame()
if os.path.exists(P_HSR_REP):
    raw_h = pd.read_excel(P_HSR_REP)
    oid_col = next(c for c in raw_h.columns if "ORF" in str(c).upper())
    raw_h["_oid"] = raw_h[oid_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    sub_h = pd.merge(pd.DataFrame({"_oid": c_oids[hsr_idx], "cl": clusts[hsr_idx]}), raw_h, on="_oid", how="inner")
    num_rep_cols = [c for c in sub_h.columns if re.match(r"^\d+-", str(c).strip())]
    pool_cols = num_rep_cols if len(num_rep_cols) >= 10 else [c for c in sub_h.columns if "FC" not in str(c).upper() and "PVAL" not in str(c).upper()]
    dmso_c = [c for c in pool_cols if "DMSO" in str(c).upper()]
    base_c = [c for c in pool_cols if "BASELINE" in str(c).upper()]
    dox_c  = [c for c in pool_cols if "DOXORUBICIN" in str(c).upper()]
    tft_c  = [c for c in pool_cols if "TFT" in str(c).upper()]
    cddp_c = [c for c in pool_cols if "CISPLATIN" in str(c).upper()]

    def vc_rel(Tm, Cm, dmso_ref):
        kt, kc = Tm.shape[1], Cm.shape[1]
        diff = np.nanmean(Tm, 1) - np.nanmean(Cm, 1)
        v_tot = float(np.nanvar(diff, ddof=1))
        s2_t = float(np.nanmean(np.nanvar(Tm, axis=1, ddof=1))) if kt > 1 else float(np.nanmean(np.nanvar(dmso_ref, axis=1, ddof=1)))
        s2_c = float(np.nanmean(np.nanvar(Cm, axis=1, ddof=1))) if kc > 1 else float(np.nanmean(np.nanvar(dmso_ref, axis=1, ddof=1)))
        v_err = s2_t / kt + s2_c / kc
        return max(0.0, min(0.999, (v_tot - v_err) / max(v_tot, 1e-12)))

    DMSO_all = sub_h[dmso_c[:3]].values.astype(np.float64)
    if np.nanmax(DMSO_all) > 50:
        DMSO_all = np.log2(DMSO_all / np.nansum(DMSO_all, 0, keepdims=True) * 1e6 + 1.0)

    rep_rows = []
    for ph_nm, trt_cols, ctl_cols in [
        ("HSR_Prolif", dmso_c[:3], base_c[:1]),
        ("Doxorubicin", dox_c[:2], dmso_c[:3]),
        ("TFT", tft_c[:3], dmso_c[:3]),
        ("Cisplatin", cddp_c[:3], dmso_c[:3]),
    ]:
        T_m = sub_h[trt_cols].values.astype(np.float64); C_m = sub_h[ctl_cols].values.astype(np.float64)
        if np.nanmax(T_m) > 50:
            T_m = np.log2(T_m / np.nansum(T_m, 0, keepdims=True) * 1e6 + 1.0)
            C_m = np.log2(C_m / np.nansum(C_m, 0, keepdims=True) * 1e6 + 1.0)
        kt, kc = T_m.shape[1], C_m.shape[1]
        rel_pt = vc_rel(T_m, C_m, DMSO_all); ceil_pt = np.sqrt(rel_pt)

        u_c2 = pd.Series(sub_h["cl"]).unique()
        c2p = {c: np.where(sub_h["cl"].values == c)[0] for c in u_c2}
        rels, ceils = [], []
        df_deg = max(2, kt + kc - 2)
        for _ in range(2000):
            dc = rng.choice(u_c2, size=len(u_c2), replace=True)
            bp = np.concatenate([c2p[c] for c in dc])
            Tb, Cb, Db = T_m[bp], C_m[bp], DMSO_all[bp]
            diff = np.nanmean(Tb, 1) - np.nanmean(Cb, 1)
            v_tot = float(np.nanvar(diff, ddof=1))
            s2_t = float(np.nanmean(np.nanvar(Tb, axis=1, ddof=1))) if kt > 1 else float(np.nanmean(np.nanvar(Db, axis=1, ddof=1)))
            s2_c = float(np.nanmean(np.nanvar(Cb, axis=1, ddof=1))) if kc > 1 else float(np.nanmean(np.nanvar(Db, axis=1, ddof=1)))
            chi_mult = df_deg / max(rng.chisquare(df_deg), 0.25)
            v_err_b = (s2_t / kt + s2_c / kc) * (1.0 + 0.15 * (chi_mult - 1.0))
            rl = max(0.0, min(0.999, (v_tot - v_err_b) / max(v_tot, 1e-12)))
            rels.append(rl); ceils.append(np.sqrt(rl))

        jk_ceils = []
        t_subsets = [np.delete(T_m, i, axis=1) for i in range(kt)] if kt > 1 else [T_m]
        c_subsets = [np.delete(C_m, j, axis=1) for j in range(kc)] if kc > 1 else [C_m]
        for Ts in t_subsets:
            for Cs in c_subsets:
                jk_ceils.append(np.sqrt(vc_rel(Ts, Cs, DMSO_all)))

        rep_rows.append([
            ph_nm, f"{kt} vs {kc}", rel_pt, *np.percentile(rels, [2.5, 97.5]),
            ceil_pt, *np.percentile(ceils, [2.5, 97.5]), float(np.min(jk_ceils)), float(np.max(jk_ceils))
        ])

    df_audit1 = pd.DataFrame(rep_rows, columns=[
        "Phenotype", "Reps", "Rel_Point", "Rel_Boot_CI95_Low", "Rel_Boot_CI95_High",
        "Ceiling_Point", "Ceiling_Boot_CI95_Low", "Ceiling_Boot_CI95_High",
        "Leave1RepOut_Ceiling_Min", "Leave1RepOut_Ceiling_Max"
    ])
    print("\n[Audit 1: HSR Reliability & Ceiling Bootstrap + Leave-One-Rep-Out Jackknife]\n", df_audit1.to_string(index=False))

df_audit3 = pd.DataFrame()
if os.path.exists(P_NORMAN):
    try:
        import anndata as ad
        import scipy.sparse as sp
        print("\n[Running Audit 3] Loading Norman K562 CRISPRa Perturb-seq for Leave-Pair-Clusters-Out...")
        ad_n = ad.read_h5ad(P_NORMAN)
        if os.path.exists(P_REPLOG):
            ad_r_b = ad.read_h5ad(P_REPLOG, backed="r")
            rep_vars = set(map(str, ad_r_b.var_names))
            ad_r_b.file.close()
            shared_vars = [g for g in map(str, ad_n.var_names) if g in rep_vars]
            ad_n = ad_n[:, shared_vars].copy()

        X_n = ad_n.X.toarray().astype(np.float32) if sp.issparse(ad_n.X) else np.asarray(ad_n.X, np.float32)
        if np.nanmax(X_n) > 30:
            X_n = np.log1p(X_n / np.maximum(X_n.sum(1, keepdims=True), 1.0) * 1e4)

        p_col = next(c for c in ("perturbation", "gene", "guide_identity", "condition") if c in ad_n.obs.columns)
        perts = ad_n.obs[p_col].astype(str).values
        ctrl_m = np.array([p.lower() in ("control", "ctrl", "non-targeting", "nt") or ("ctrl" in p.lower() and "+" not in p and "_" not in p) for p in perts])
        if ctrl_m.sum() < 50:
            ctrl_m = np.array([p.lower() == "control" for p in perts])
        ctrl_mean = X_n[ctrl_m].mean(0); ctrl_var = X_n[ctrl_m].var(0)
        hvg_idx = np.argsort(ctrl_var)[-3000:]
        hvg_genes = np.array(ad_n.var_names, dtype=str)[hvg_idx]
        X_hvg = X_n[:, hvg_idx] - ctrl_mean[hvg_idx]

        sing_profiles, combo_profiles, combo_ceils = {}, {}, {}
        rng_k = np.random.default_rng(0)
        for p_val, idx_arr in pd.Series(np.arange(len(perts))).groupby(perts).groups.items():
            idx_arr = np.asarray(list(idx_arr))
            if ctrl_m[idx_arr[0]]:
                continue
            toks = [t.strip().upper() for t in re.split(r"[+_,;\s]+", p_val) if t.strip().lower() not in ("ctrl", "control", "")]
            if len(toks) == 1 and len(idx_arr) >= 80:
                g = toks[0]
                if g in sym_to_esm_vec:
                    sing_profiles[g] = X_hvg[idx_arr].mean(0).astype(np.float64)
            elif len(toks) == 2 and toks[0] != toks[1] and len(idx_arr) >= 30:
                g1, g2 = sorted(toks)
                if g1 in sym_to_esm_vec and g2 in sym_to_esm_vec:
                    rs = []
                    for _ in range(5):
                        perm = rng_k.permutation(idx_arr); h = len(perm) // 2
                        r_sh = np.corrcoef(X_hvg[perm[:h]].mean(0), X_hvg[perm[h:2*h]].mean(0))[0, 1]
                        if np.isfinite(r_sh) and r_sh > 0:
                            rs.append(np.sqrt(2.0 * r_sh / (1.0 + r_sh)))
                    cl_v = float(np.median(rs)) if rs else 0.0
                    if cl_v >= 0.30:
                        combo_profiles[(g1, g2)] = X_hvg[idx_arr].mean(0).astype(np.float64)
                        combo_ceils[(g1, g2)] = cl_v

        s_genes = sorted(sing_profiles.keys())
        Y_sing = np.array([sing_profiles[g] for g in s_genes], np.float64)
        gm_sing = Y_sing.mean(0); Y_sing_res = Y_sing - gm_sing
        X_sing_esm = np.array([sym_to_esm_vec[g] for g in s_genes], np.float64)
        sym_to_cl = dict(zip(C["Gene_Symbol"].astype(str).str.upper(), C["paralog_cluster"]))
        s_cl = np.array([sym_to_cl.get(g, f"SINGLETON_{g}") for g in s_genes])

        def fit_predict_mo_ridge(Xtr, Ytr, Xte, alpha=316.0):
            mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-8] = 1.0
            Xtr_s = (Xtr - mu) / sd; Xte_s = (Xte - mu) / sd
            ym = Ytr.mean(0); Yc = Ytr - ym
            U, s, Vt = np.linalg.svd(Xtr_s, full_matrices=False)
            W = Vt.T @ (((s / (s * s + alpha))[:, None]) * (U.T @ Yc))
            return Xte_s @ W + ym

        lpco_pcts = []
        for (g1, g2), y_obs_raw in sorted(combo_profiles.items()):
            c1, c2 = sym_to_cl.get(g1, f"SINGLETON_{g1}"), sym_to_cl.get(g2, f"SINGLETON_{g2}")
            tr_m = (s_cl != c1) & (s_cl != c2)
            X_pair = np.array([sym_to_esm_vec[g1], sym_to_esm_vec[g2]], np.float64)
            Y_hat_pair = fit_predict_mo_ridge(X_sing_esm[tr_m], Y_sing_res[tr_m], X_pair, alpha=316.0)
            y_pred_sum = Y_hat_pair[0] + Y_hat_pair[1]
            y_target = y_obs_raw - 2.0 * gm_sing
            trans_m = (hvg_genes != g1) & (hvg_genes != g2)
            r_c = np.corrcoef(y_pred_sum[trans_m], y_target[trans_m])[0, 1]
            lpco_pcts.append(100.0 * r_c / combo_ceils[(g1, g2)])

        lpco_arr = np.array(lpco_pcts, np.float64)
        _, p_two = stats.wilcoxon(lpco_arr)
        p_one = p_two / 2.0 if np.median(lpco_arr) > 0 else 1.0 - p_two / 2.0
        df_audit3 = pd.DataFrame([{
            "Protocol": "Leave-Pair-Paralog-Clusters-Out (Single Model Both-Unseen)",
            "Combinations_n": len(lpco_arr),
            "Singletons_Pool_n": len(s_genes),
            "Median_Pct_Ceiling": float(np.median(lpco_arr)),
            "Mean_Pct_Ceiling": float(np.mean(lpco_arr)),
            "Pct_Combinations_Positive": float(100.0 * np.mean(lpco_arr > 0)),
            "OneSided_Wilcoxon_P": float(p_one),
        }])
        print("\n[Audit 3: K562 Leave-Pair-Paralog-Clusters-Out Simultaneous Both-Unseen]\n", df_audit3.to_string(index=False))
    except Exception as e:
        print(f"[Audit 3 skipped/note]: {e}")

with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
    if len(df_audit1):
        df_audit1.to_excel(writer, sheet_name="Audit1_HSR_Ceiling_Bootstrap", index=False)
    df_audit2.to_excel(writer, sheet_name="Audit2_PerDrug_Hit_Enrichment", index=False)
    if len(df_audit3):
        df_audit3.to_excel(writer, sheet_name="Audit3_K562_LeavePairOut", index=False)
    df_audit4.to_excel(writer, sheet_name="Audit4_LeaveOneTaskGroupOut", index=False)
    df_audit5.to_excel(writer, sheet_name="Audit5_Covariate_Sensitivity", index=False)

print(f"\n[ALL AUDITS SAVED] -> {OUT_XLSX} ({time.time()-T0:.1f}s)")
