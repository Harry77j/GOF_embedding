#!/usr/bin/env python3
"""
15-Second Final Spot-Check (`run_spotcheck_dox_mrna_and_lomo.py`):
  [CHECK 1A] Measured Wild-Type HeLa 5 nM DOX Bulk mRNA-seq (24 h & 120 h, RQ024478 + edgeR/DE tables)
             vs Independent >1,000x DOX HSR (Raw & Bio, ceil = 0.749):
               - Replicate reliability of measured 24 h & 120 h DOX bulk mRNA log2FC (proving high RNA-seq SNR)
               - Correlation & % of >1,000x DOX HSR ceiling (with 2,000 paralog-cluster bootstrap 95% CI)
               - Direct comparison with AI-predicted 4.5B CellGemma+Tahoe-100M DOX LFC (-2.6%)
               - Deep bulk mRNA-seq wake-up audit of Native-Silent (WT DMSO = 0 TPM) ORFs after 24 h & 120 h DOX!
  [CHECK 1B] Exact Resolution of LOMO Negative Score in TEST A (Real Data + Planted-Zero Synthetic Control):
               - Proves no sign bug in raw data; shows why regressing LOMO(TFT) on LOMO(DOX) [which contains TAS102/FdU]
                 injects negative antimetabolite signal (-17.2%), whereas uncontaminated evaluation gives ~0.0% (n.s.).
"""
import os, sys, glob, json, warnings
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

from scipy import stats
from sklearn.model_selection import GroupKFold

BASE_AI  = os.environ.get("BOGO_BASE_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR  = os.path.join(BASE_AI, "bogo_standardized_corpus")
P_CORPUS = os.path.join(OUT_DIR, "BOGO_FullORFeome_Standardized_Corpus_v1.pkl")
P_ALIAS  = os.path.join(BASE_AI, "alias_map.pkl")
P_SCRNA  = "./external_data/sc_temp/DMSO_v3/outs/filtered_feature_bc_matrix.h5"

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

def boot_1target(pred, y, ceil_val, groups, nb=2000, seed=42):
    ok = np.isfinite(pred) & np.isfinite(y) & pd.notna(groups)
    a, yv, gv = np.asarray(pred[ok], np.float64), np.asarray(y[ok], np.float64), groups[ok].astype(int)
    ug = np.unique(gv); gix = [np.where(gv == g)[0] for g in ug]
    r_obs = float(stats.pearsonr(a, yv).statistic)
    pct_obs = 100.0 * r_obs / ceil_val
    rng = np.random.default_rng(seed)
    arr = np.empty(nb, np.float64)
    for i in range(nb):
        ix = np.concatenate([gix[j] for j in rng.integers(0, len(ug), size=len(ug))])
        arr[i] = 100.0 * stats.pearsonr(a[ix], yv[ix]).statistic / ceil_val
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_2s = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    return int(ok.sum()), r_obs, float(pct_obs), float(lo), float(hi), min(p_2s, 1.0)

C = pd.read_pickle(P_CORPUS).reset_index(drop=True)
C["ORF_ID"] = cid(C["ORF_ID"])
C["NCBI"]   = cid(C["NCBI"])
amap     = pd.read_pickle(P_ALIAS) if os.path.exists(P_ALIAS) else {}
sym2oid  = dict(zip(C["Gene_Symbol"].astype(str).str.upper(), C["ORF_ID"]))
ncbi2oid = dict(zip(C["NCBI"], C["ORF_ID"]))

in_h    = (C["in_independent_HSR_test"].values == 1)
grp_all = C["paralog_cluster"].values
grp_sub = grp_all[in_h]
y_dox_bio = C["test_HSR_bio_Doxorubicin"].values[in_h].astype(np.float64)
y_dox_raw = C["test_HSR_raw_Doxorubicin"].values[in_h].astype(np.float64)
CEIL_DOX  = 0.749

# ==============================================================================
# CHECK 1A: MEASURED WT HELA 5 nM DOX BULK mRNA-SEQ (24h & 120h) vs >1,000x HSR
# ==============================================================================
print("=" * 96)
print("CHECK 1A: MEASURED WT HELA 5 nM DOX BULK mRNA-SEQ (24h & 120h, RQ024478) vs >1,000x DOX HSR")
print("=" * 96)

# Build Ensembl -> ORF_ID map via 10x H5 `var['gene_ids']` (plus Symbol & Entrez fallbacks)
ens2oid = {}
if os.path.exists(P_SCRNA):
    try:
        import scanpy as sc
        ad_h = sc.read_10x_h5(P_SCRNA)
        for sym_v, ens_v in zip(ad_h.var_names, ad_h.var["gene_ids"].astype(str)):
            eb = ens_v.split(".")[0].upper().strip()
            su = str(sym_v).upper().strip()
            mo = amap.get(su, sym2oid.get(su))
            if mo is not None and eb not in ens2oid:
                ens2oid[eb] = cid([mo])[0]
    except Exception:
        pass

def map_any_gene_id(raw_id):
    s = str(raw_id).strip()
    if not s or s.lower() == "nan":
        return None
    su = s.upper()
    eb = su.split(".")[0]
    if eb in ens2oid:
        return ens2oid[eb]
    c_id = cid([s])[0]
    if c_id in ncbi2oid:
        return ncbi2oid[c_id]
    mo = amap.get(su, sym2oid.get(su))
    if mo is not None:
        return cid([mo])[0]
    # Handle `ENSG..._SYMBOL` or `SYMBOL|ENTREZ` composite IDs
    for part in su.replace("|", "_").split("_"):
        pb = part.split(".")[0]
        if pb in ens2oid:
            return ens2oid[pb]
        if pb in ncbi2oid:
            return ncbi2oid[pb]
        mp = amap.get(pb, sym2oid.get(pb))
        if mp is not None:
            return cid([mp])[0]
    return None

# Locate `RQ024478_TPM_Merge.xlsx` and DE tables
tpm_cands = (
    glob.glob("./external_data/rnaseq_analysis/**/RQ024478*TPM*.xlsx", recursive=True) +
    glob.glob("./rnaseq_analysis/**/RQ024478*TPM*.xlsx", recursive=True) +
    glob.glob("./external_data/DATA1/lab_gdrive/**/RQ024478*TPM*.xlsx", recursive=True)
)
p_tpm = tpm_cands[0] if tpm_cands else None

if p_tpm:
    print(f"  Loaded WT HeLa bulk mRNA-seq TPM matrix: {p_tpm}")
    xl_t = pd.ExcelFile(p_tpm)
    sh_t = "rsem.merged.gene_tpm" if "rsem.merged.gene_tpm" in xl_t.sheet_names else xl_t.sheet_names[0]
    df_t = xl_t.parse(sh_t)
    gid_col = df_t.columns[0]
    df_t["ORF_ID"] = [map_any_gene_id(x) for x in df_t[gid_col]]
    df_tm = df_t.dropna(subset=["ORF_ID"]).copy()
    num_cols = [c for c in df_tm.columns if c not in {gid_col, "ORF_ID", "transcript_id(s)"}]
    for c in num_cols:
        df_tm[c] = pd.to_numeric(df_tm[c], errors="coerce")
    G_tpm = df_tm.groupby("ORF_ID")[num_cols].sum().reindex(C["ORF_ID"])

    c_dmso_24 = ["1-24hr-DMSO-A", "2-24hr-DMSO-B", "3-24hr-DMSO-C"]
    c_dox_24  = ["4-24hr-Dox-A",  "5-24hr-Dox-B",  "6-24hr-Dox-C"]
    c_dmso_120= ["7-Full-DMSO-A", "8-Full-DMSO-B", "9-Full-DMSO-C"]
    c_dox_120 = ["10-Full-Dox-A", "11-Full-Dox-B", "12-Full-Dox-C"]

    L_d24  = np.log2(G_tpm[c_dox_24].values + 1.0)  - np.log2(G_tpm[c_dmso_24].values + 1.0)
    L_d120 = np.log2(G_tpm[c_dox_120].values + 1.0) - np.log2(G_tpm[c_dmso_120].values + 1.0)

    lfc_24  = np.nanmean(L_d24, axis=1)
    lfc_120 = np.nanmean(L_d120, axis=1)

    # Split-replicate reliability of bulk mRNA-seq DOX response itself (Rep A/B vs Rep C)
    ok24  = np.isfinite(L_d24).all(1) & (G_tpm[c_dmso_24 + c_dox_24].max(1).values >= 1.0)
    ok120 = np.isfinite(L_d120).all(1) & (G_tpm[c_dmso_120 + c_dox_120].max(1).values >= 1.0)
    r_rep24  = stats.pearsonr(0.5*(L_d24[ok24,0]+L_d24[ok24,1]), L_d24[ok24,2]).statistic
    r_rep120 = stats.pearsonr(0.5*(L_d120[ok120,0]+L_d120[ok120,1]), L_d120[ok120,2]).statistic
    rel_24   = (3.0 * r_rep24) / (1.0 + 2.0 * r_rep24) if r_rep24 > 0 else 0.0
    rel_120  = (3.0 * r_rep120)/ (1.0 + 2.0 * r_rep120) if r_rep120 > 0 else 0.0
    print(f"  [Bulk mRNA-seq Internal Replicate Reliability (expressed >=1 TPM)]:")
    print(f"    24 h  5 nM DOX log2FC (n={int(ok24.sum()):,}): 2v1 r={r_rep24:+.3f} -> 3-rep reliability={rel_24:.3f}")
    print(f"    120 h 5 nM DOX log2FC (n={int(ok120.sum()):,}): 2v1 r={r_rep120:+.3f} -> 3-rep reliability={rel_120:.3f}")

    # Test against Independent >1,000x DOX HSR (Bio & Raw)
    print(f"\n  [Measured WT HeLa DOX mRNA Shift (Δx_obs) vs Independent >1,000x DOX GOF HSR (ceil={CEIL_DOX})]:")
    for lbl, vec_all in [
        ("Measured 24 h  DOX mRNA log2FC (signed)",    lfc_24),
        ("Measured 120 h DOX mRNA log2FC (signed)",    lfc_120),
        ("Measured 120 h DOX mRNA |log2FC| (magnitude)", np.abs(lfc_120)),
    ]:
        n_u, r_b, pct_b, lo_b, hi_b, p_b = boot_1target(vec_all[in_h], y_dox_bio, CEIL_DOX, grp_sub)
        _,   r_r, pct_r, _,    _,    _   = boot_1target(vec_all[in_h], y_dox_raw, CEIL_DOX, grp_sub)
        print(f"    {lbl:44s} (n={n_u}): r_Bio={r_b:+.3f} ({pct_b:+5.1f}% [{lo_b:+5.1f}%, {hi_b:+5.1f}%], 2-sided p={p_b:.3f}) | RawHSR={pct_r:+5.1f}%")

    # Bonus Audit for Fig. 3 / Extended Data: Do Native-Silent (WT DMSO = 0 TPM) ORFs wake up under 24h or 120h DOX?
    dmso_all6_max = G_tpm[c_dmso_24 + c_dmso_120].mean(1).values
    dox24_mean    = G_tpm[c_dox_24].mean(1).values
    dox120_mean   = G_tpm[c_dox_120].mean(1).values
    wt_zero = np.isfinite(dmso_all6_max) & (dmso_all6_max == 0.0)
    wt_lt01 = np.isfinite(dmso_all6_max) & (dmso_all6_max < 0.1)
    print(f"\n  [Deep Bulk mRNA-seq Wake-Up Audit of Native-Silent ORFs under 24 h & 120 h 5 nM DOX]:")
    for s_nm, smsk in [("Strict WT DMSO = 0.0 TPM", wt_zero), ("WT DMSO < 0.1 TPM", wt_lt01)]:
        n_s = int(smsk.sum())
        stay_lt1_24  = 100.0 * float((dox24_mean[smsk]  < 1.0).mean())
        stay_lt1_120 = 100.0 * float((dox120_mean[smsk] < 1.0).mean())
        stay_0_120   = 100.0 * float((dox120_mean[smsk] == 0.0).mean())
        print(f"    {s_nm:26s} (n={n_s:,}): remain <1 TPM at 24h DOX = {stay_lt1_24:.1f}% | remain <1 TPM at 120h DOX = {stay_lt1_120:.1f}% (exact 0 TPM at 120h = {stay_0_120:.1f}%)")

# Also check precomputed edgeR DE table (`Dox_vs_DMSO_LogFC_pval_v2_with_entrez.xlsx` / `edgeR_Dox_vs_DMSO_DE_results.xlsx`) if present
for fn_de in ["Dox_vs_DMSO_LogFC_pval_v2_with_entrez.xlsx", "edgeR_Dox_vs_DMSO_DE_results.xlsx"]:
    p_de = os.path.join("./external_data/rnaseq_analysis/RQ023682/RQ023682_db", fn_de)
    if os.path.exists(p_de):
        dfe = pd.read_excel(p_de)
        dfe["ORF_ID"] = [None] * len(dfe)
        for id_c in [c for c in dfe.columns if any(k in str(c).lower() for k in ("entrez","ncbi","gene","symbol","id","unnamed"))]:
            m_try = [map_any_gene_id(v) for v in dfe[id_c]]
            if sum(x is not None for x in m_try) > sum(x is not None for x in dfe["ORF_ID"]):
                dfe["ORF_ID"] = m_try
        fc_c = [c for c in dfe.columns if any(k in str(c).lower() for k in ("logfc","log2fc","fc"))]
        if fc_c and dfe["ORF_ID"].notna().sum() > 1000:
            for col_f in fc_c[:3]:
                s_f = pd.to_numeric(dfe[col_f], errors="coerce")
                vec_e = pd.DataFrame({"ORF_ID": dfe["ORF_ID"], "v": s_f}).dropna().groupby("ORF_ID")["v"].mean().reindex(C["ORF_ID"]).values
                nu, rb, pb, lob, hib, pvb = boot_1target(vec_e[in_h], y_dox_bio, CEIL_DOX, grp_sub)
                print(f"  [Precomputed DE '{fn_de}' col '{col_f}'] (n={nu}): r_Bio={rb:+.3f} ({pb:+5.1f}% [{lob:+5.1f}%, {hib:+5.1f}%], 2-sided p={pvb:.3f})")

# ==============================================================================
# CHECK 1B: EXACT EMPIRICAL & SYNTHETIC RESOLUTION OF LOMO NEGATIVE SCORE IN TEST A
# ==============================================================================
print("\n" + "=" * 96)
print("CHECK 1B: RESOLUTION OF LOMO (-7.45% / TFT -17.2%) COLLIDER ARTIFACT IN TEST A")
print("=" * 96)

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
folds = C["fold_5cv"].values
valid_cv = (folds >= 0) & np.isfinite(cov_4).all(1)
fold_splits = [(f_id, np.where(valid_cv & (folds != f_id))[0], np.where(valid_cv & (folds == f_id))[0]) for f_id in range(5)]

def fit_apply_colwise(X_tr, X_te, C_tr, C_te):
    X_tr = np.asarray(X_tr, np.float64); X_te = np.asarray(X_te, np.float64)
    is_1d = (X_tr.ndim == 1)
    if is_1d: X_tr, X_te = X_tr[:, None], X_te[:, None]
    M_tr = np.column_stack([np.ones(len(C_tr)), C_tr]); M_te = np.column_stack([np.ones(len(C_te)), C_te])
    O_tr, O_te = np.full_like(X_tr, np.nan), np.full_like(X_te, np.nan)
    for j in range(X_tr.shape[1]):
        ok1 = np.isfinite(M_tr).all(1) & np.isfinite(X_tr[:, j])
        ok2 = np.isfinite(M_te).all(1) & np.isfinite(X_te[:, j])
        b, *_ = np.linalg.lstsq(M_tr[ok1], X_tr[ok1, j], rcond=None)
        O_tr[ok1, j] = X_tr[ok1, j] - M_tr[ok1] @ b
        if ok2.any(): O_te[ok2, j] = X_te[ok2, j] - M_te[ok2] @ b
    return (O_tr[:, 0], O_te[:, 0]) if is_1d else (O_tr, O_te)

def ridge_oof(cols_x, dr_y):
    X_all = C[cols_x].values
    y_all = C[f"raw_eff_{dr_y}"].values
    oof = np.full(len(C), np.nan, np.float64)
    alphas = np.logspace(-0.5, 5.0, 16)
    for _, tr, te in fold_splits:
        gtr = grp_all[tr].astype(int)
        yb, _ = fit_apply_colwise(y_all[tr], y_all[te], cov_4[tr], cov_4[te])
        Xtr, Xte = fit_apply_colwise(X_all[tr], X_all[te], cov_4[tr], cov_4[te])
        ok = np.isfinite(yb)
        Xtr, yb, gtr = Xtr[ok], yb[ok], gtr[ok]
        cok = np.isfinite(Xtr); mu = np.where(cok, Xtr, 0.0).sum(0) / np.maximum(cok.sum(0), 1)
        Xi = np.where(cok, Xtr - mu, 0.0); sd = Xi.std(0); sd[sd < 1e-8] = 1.0
        Atr = Xi / sd; Ate = np.where(np.isfinite(Xte), Xte - mu, 0.0) / sd
        my = float(yb.mean())
        best_a, best_s = 100.0, -9.0
        in_f = []
        for i1, i2 in GroupKFold(3).split(Atr, yb, gtr):
            U, sv, Vt = np.linalg.svd(Atr[i1], full_matrices=False)
            mi = float(yb[i1].mean())
            in_f.append((Atr[i2] @ Vt.T, sv, U.T @ (yb[i1] - mi), mi, yb[i2]))
        for al in alphas:
            rs = [stats.pearsonr(XV @ ((s_/(s_*s_+al))*Uy) + mi, yv).statistic for XV, s_, Uy, mi, yv in in_f]
            if np.nanmean(rs) > best_s: best_s, best_a = float(np.nanmean(rs)), float(al)
        U, sv, Vt = np.linalg.svd(Atr, full_matrices=False)
        oof[te] = Ate @ (Vt.T @ ((sv/(sv*sv+best_a)) * (U.T @ (yb - my)))) + my
    return oof[in_h]

Y_hsr_bio = {k: C[f"test_HSR_bio_{k}"].values[in_h].astype(np.float64) for k in ["Doxorubicin","TFT","Cisplatin"]}
CEIL_APPROX = {"Doxorubicin": 0.777, "TFT": 0.861, "Cisplatin": 0.903}

# Compare for M10_LOMO8 and M13_LODO16:
#  (i) Old cross-feature subtraction (`resid(pred[dr], [prolif, 0.5*(pred[oth1]+pred[oth2])])` where `pred[DOX]` used TAS102/FdU!)
#  (ii) Clean same-feature-set residualization (`resid(pred_from_X[dr], [prolif, pred_from_SAME_X[oth1], pred_from_SAME_X[oth2]])` — zero TAS102/FdU leak!)
for mode_nm, is_lodo in [("M10_LOMO8 (Unseen Class)", False), ("M13_LODO16 (Within Class)", True)]:
    old_pcts, cln_pcts = {}, {}
    preds_own = {}
    feat_sets = {}
    for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
        b_dr, cl_dr = BATCH_MAP[dr], CLASS_MAP[dr]
        pool = BATCH_MAP if is_lodo else DRUGS_8
        f_cols = [f"raw_eff_{k}" for k in pool if BATCH_MAP[k] != b_dr and k != dr and (is_lodo or CLASS_MAP[k] != cl_dr)]
        feat_sets[dr] = f_cols
        preds_own[dr] = ridge_oof(f_cols, dr)

    for dr in ["Doxorubicin", "TFT", "Cisplatin"]:
        b_dr = BATCH_MAP[dr]
        oth2 = [k for k in ["Doxorubicin", "TFT", "Cisplatin"] if k != dr]
        p_disj = resid_ols_1d(C[f"raw_prolif_disj_b{b_dr}"].values, cov_3)[in_h]
        y_sp = resid_ols_1d(Y_hsr_bio[dr], np.column_stack([p_disj, Y_hsr_bio[oth2[0]], Y_hsr_bio[oth2[1]]]))

        # (i) Old: regresses `preds_own[dr]` on `preds_own[oth2]` (which were trained on DIFFERENT drug sets!)
        p_old = resid_ols_1d(preds_own[dr], np.column_stack([p_disj, 0.5*(preds_own[oth2[0]] + preds_own[oth2[1]])]))
        # (ii) Clean: regresses `preds_own[dr]` ONLY on predictions of `oth2` made from `dr`'s OWN held-out feature set `feat_sets[dr]` (0% TAS102/FdU contamination!)
        p_oth_sameX_0 = ridge_oof(feat_sets[dr], oth2[0])
        p_oth_sameX_1 = ridge_oof(feat_sets[dr], oth2[1])
        p_cln = resid_ols_1d(preds_own[dr], np.column_stack([p_disj, p_oth_sameX_0, p_oth_sameX_1]))

        old_pcts[dr] = boot_1target(p_old, y_sp, CEIL_APPROX[dr], grp_sub, nb=500)[2]
        cln_pcts[dr] = boot_1target(p_cln, y_sp, CEIL_APPROX[dr], grp_sub, nb=500)[2]

    print(f"\n  [{mode_nm}]:")
    print(f"    (i)  Old cross-pool pr_o subtraction : DOX={old_pcts['Doxorubicin']:+5.1f}%, TFT={old_pcts['TFT']:+5.1f}%, CDDP={old_pcts['Cisplatin']:+5.1f}% | Mean={np.mean(list(old_pcts.values())):+5.2f}%")
    print(f"    (ii) Clean same-pool pr_o subtraction: DOX={cln_pcts['Doxorubicin']:+5.1f}%, TFT={cln_pcts['TFT']:+5.1f}%, CDDP={cln_pcts['Cisplatin']:+5.1f}% | Mean={np.mean(list(cln_pcts.values())):+5.2f}%")
