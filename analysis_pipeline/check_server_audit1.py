#!/usr/bin/env python3
import os, re
import numpy as np
import pandas as pd

BASE_AI  = os.environ.get("BOGO_BASE_DIR", ".")
CORP_DIR = os.environ.get("BOGO_CORP_DIR", os.path.join(BASE_AI, "bogo_standardized_corpus"))
P_CORPUS = os.environ.get("BOGO_CORPUS_PKL", os.path.join(CORP_DIR, "BOGO_FullORFeome_Standardized_Corpus_v1.pkl"))
P_BUILD  = os.path.join(BASE_AI, "build_and_benchmark_gof_corpus.py")

_orig_sd = pd.StringDtype.__init__
def _compat_sd(self, storage=None, *a, **kw):
    return _orig_sd(self, storage=storage)
pd.StringDtype.__init__ = _compat_sd
try:
    from pandas.core.arrays.string_ import StringDtype as _SDC
    _SDC.__init__ = _compat_sd
except Exception:
    pass

hsr_xlsx_candidates = []
if os.path.exists(P_BUILD):
    b_txt = open(P_BUILD, encoding="utf-8").read()
    b_lines = b_txt.splitlines()
    print("=== [1A] Paths & Functions in build_and_benchmark_gof_corpus.py ===")
    for i, ln in enumerate(b_lines):
        if any(k in ln for k in ("RQ024918", "20240522_HSR", "HSR_Prolif", "HSR GOLD TEST", "def ")):
            if "def " in ln and not any(w in ln.lower() for w in ("rel", "ceil", "hsr", "vc", "cpm")):
                continue
            print(f"  L{i+1:04d}: {ln}")
        for m in re.findall(r'["\'](/[^"\']*RQ024918[^"\']*\.xlsx)["\']', ln):
            if os.path.exists(m) and m not in hsr_xlsx_candidates:
                hsr_xlsx_candidates.append(m)

    print("\n=== [1B] Exact HSR Ceiling Code Block in build_and_benchmark_gof_corpus.py ===")
    shown = set()
    for i, ln in enumerate(b_lines):
        if any(k in ln for k in ("HSR GOLD TEST", "test_HSR_raw_HSR_Prolif")) or (
            ln.strip().startswith("def ") and any(w in ln.lower() for w in ("rel", "ceil", "hsr"))
        ):
            lo, hi = (max(0, i - 65), min(len(b_lines), i + 10)) if "HSR GOLD TEST" in b_lines[i] else (max(0, i - 5), min(len(b_lines), i + 35))
            for k in range(lo, hi):
                if k not in shown:
                    print(f"  {k+1:04d}: {b_lines[k]}")
                    shown.add(k)
            print("  " + "-" * 70)

default_hsr = "./external_data/DATA1/kimlab_gdrive/KBJ/20241121_백업/2.Work/결과값/Bioinformatic/Harry/High Saturation Retesting/RQ024918_all_meanFC_allpval.xlsx"
if os.path.exists(default_hsr) and default_hsr not in hsr_xlsx_candidates:
    hsr_xlsx_candidates.append(default_hsr)

C = pd.read_pickle(P_CORPUS).reset_index(drop=True)
hsr_sub = C[C["in_independent_HSR_test"] == 1][
    ["ORF_ID", "paralog_cluster", "test_HSR_raw_HSR_Prolif",
     "test_HSR_raw_Doxorubicin", "test_HSR_raw_TFT", "test_HSR_raw_Cisplatin"]
].copy()
hsr_sub["_oid"] = hsr_sub["ORF_ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
print(f"\n[2] Loaded BOGO-Std-v1 HSR subset: n={len(hsr_sub)} ORFs")

for x_path in hsr_xlsx_candidates:
    print(f"\n=== Testing Replicate File: {x_path} ===")
    raw_h = pd.read_excel(x_path)
    oid_col = next(c for c in raw_h.columns if "ORF" in str(c).upper())
    raw_h["_oid"] = raw_h[oid_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    num_cols = [c for c in raw_h.columns if re.match(r"^\d+-", str(c).strip())]
    print(f"  Total rows in Excel = {len(raw_h)} | Numbered replicate cols ({len(num_cols)}): {num_cols}")

    for norm_mode in ["full_table_mask0", "full_table_keep0", "subset_2165_keep0"]:
        rh = raw_h[["_oid"] + num_cols].copy()
        if norm_mode == "subset_2165_keep0":
            rh = pd.merge(hsr_sub[["_oid"]], rh, on="_oid", how="inner")
        for col in num_cols:
            v = pd.to_numeric(rh[col], errors="coerce").values.astype(np.float64)
            if np.nanmax(v) > 50:
                tot = np.nansum(v)
                rh[col] = np.where(v > 0, np.log2(v / tot * 1e6 + 1.0), np.nan) if "mask0" in norm_mode else np.log2(v / tot * 1e6 + 1.0)
            else:
                rh[col] = v
        m = pd.merge(hsr_sub, rh, on="_oid", how="inner")
        dmso_c = [c for c in num_cols if "DMSO" in str(c).upper()][:3]
        base_c = [c for c in num_cols if "BASELINE" in str(c).upper()]
        dox_c  = [c for c in num_cols if "DOXORUBICIN" in str(c).upper()][:2]
        tft_c  = [c for c in num_cols if "TFT" in str(c).upper()][:3]
        cddp_c = [c for c in num_cols if "CISPLATIN" in str(c).upper()][:3]

        D_mat = m[dmso_c].values.astype(np.float64)
        s2_d_all = float(np.nanmean(np.nanvar(D_mat, axis=1, ddof=1)))
        diffs_msg, rels_msg = [], []
        for ph, tc, cc, l_rel, l_ceil in [
            ("HSR_Prolif",  dmso_c, base_c[:1], 0.116, 0.340),
            ("Doxorubicin", dox_c,  dmso_c,     0.560, 0.749),
            ("TFT",         tft_c,  dmso_c,     0.875, 0.935),
            ("Cisplatin",   cddp_c, dmso_c,     0.889, 0.943),
        ]:
            Tm = m[tc].values.astype(np.float64)
            Cm = m[cc].values.astype(np.float64)
            rec_diff = np.nanmean(Tm, 1) - np.nanmean(Cm, 1)
            locked_y = m[f"test_HSR_raw_{ph}"].values.astype(np.float64)
            ok_cmp = np.isfinite(rec_diff) & np.isfinite(locked_y)
            max_ad = float(np.max(np.abs(rec_diff[ok_cmp] - locked_y[ok_cmp]))) if ok_cmp.sum() else np.nan
            r_cmp  = float(np.corrcoef(rec_diff[ok_cmp], locked_y[ok_cmp])[0, 1]) if ok_cmp.sum() else np.nan

            ok_v = np.isfinite(locked_y) & np.isfinite(Tm).all(1) & np.isfinite(Cm).all(1)
            kt, kc = Tm.shape[1], Cm.shape[1]
            v_tot = float(np.var(locked_y[ok_v], ddof=1))
            s2_t  = float(np.mean(np.var(Tm[ok_v], axis=1, ddof=1))) if kt > 1 else s2_d_all
            s2_c  = float(np.mean(np.var(Cm[ok_v], axis=1, ddof=1))) if kc > 1 else s2_d_all
            rel_v = (v_tot - (s2_t / kt + s2_c / kc)) / v_tot
            ceil_v = float(np.sqrt(max(0.0, rel_v)))
            diffs_msg.append(f"{ph}: max|Δ|={max_ad:.5f} (r={r_cmp:.5f}, n={ok_v.sum()})")
            rels_msg.append(f"{ph}: rel={rel_v:.4f} (lock {l_rel:.3f}), ceil={ceil_v:.4f} (lock {l_ceil:.3f})")

        print(f"\n  --- Mode: {norm_mode} (base_cols={base_c}) ---")
        print("    Match vs Corpus : " + " | ".join(diffs_msg))
        print("    Ceilings        : " + " | ".join(rels_msg))

        if norm_mode == "full_table_mask0":
            rng = np.random.default_rng(42)
            out_rows = []
            for ph, tc, cc, l_rel, l_ceil in [
                ("HSR_Prolif",  dmso_c, base_c[:1], 0.116, 0.340),
                ("Doxorubicin", dox_c,  dmso_c,     0.560, 0.749),
                ("TFT",         tft_c,  dmso_c,     0.875, 0.935),
                ("Cisplatin",   cddp_c, dmso_c,     0.889, 0.943),
            ]:
                Tm = m[tc].values.astype(np.float64)
                Cm = m[cc].values.astype(np.float64)
                Dm = m[dmso_c].values.astype(np.float64)
                locked_y = m[f"test_HSR_raw_{ph}"].values.astype(np.float64)
                ok = np.isfinite(locked_y) & np.isfinite(Tm).all(1) & np.isfinite(Cm).all(1) & np.isfinite(Dm).all(1)
                Tm, Cm, Dm = Tm[ok], Cm[ok], Dm[ok]
                cl_v = m["paralog_cluster"].values[ok]
                kt, kc = Tm.shape[1], Cm.shape[1]

                s2_d0 = float(np.mean(np.var(Dm, axis=1, ddof=1)))
                s2_t0 = float(np.mean(np.var(Tm, axis=1, ddof=1))) if kt > 1 else s2_d0
                s2_c0 = float(np.mean(np.var(Cm, axis=1, ddof=1))) if kc > 1 else s2_d0

                def full_rel_est(Ta, Ca, s2t_plug, s2c_plug):
                    kts, kcs = Ta.shape[1], Ca.shape[1]
                    vt = float(np.var(Ta.mean(1) - Ca.mean(1), ddof=1))
                    st = float(np.mean(np.var(Ta, axis=1, ddof=1))) if kts > 1 else s2t_plug
                    sc = float(np.mean(np.var(Ca, axis=1, ddof=1))) if kcs > 1 else s2c_plug
                    v_true_sub = vt - (st / kts + sc / kcs)
                    v_err_full = st / kt + sc / kc
                    return v_true_sub / (v_true_sub + v_err_full)

                rel_pt = full_rel_est(Tm, Cm, s2_t0, s2_c0)
                ceil_pt = float(np.sqrt(max(0.0, rel_pt)))

                jk_ident = []
                if kt >= 3:
                    for i in range(kt):
                        jk_ident.append(float(np.sqrt(max(0.0, full_rel_est(np.delete(Tm, i, 1), Cm, s2_t0, s2_c0)))))
                if kc >= 3:
                    for j in range(kc):
                        jk_ident.append(float(np.sqrt(max(0.0, full_rel_est(Tm, np.delete(Cm, j, 1), s2_t0, s2_c0)))))

                jk_all = list(jk_ident)
                if kt == 2:
                    for i in range(kt):
                        jk_all.append(float(np.sqrt(max(0.0, full_rel_est(np.delete(Tm, i, 1), Cm, s2_t0, s2_c0)))))

                u_c = pd.Series(cl_v).unique()
                c_map = {c: np.where(cl_v == c)[0] for c in u_c}
                b_rels = []
                for _ in range(2000):
                    dc = rng.choice(u_c, size=len(u_c), replace=True)
                    bp = np.concatenate([c_map[c] for c in dc])
                    Tb, Cb, Db = Tm[bp], Cm[bp], Dm[bp]
                    sd_b = float(np.mean(np.var(Db, axis=1, ddof=1)))
                    st_b = float(np.mean(np.var(Tb, axis=1, ddof=1))) if kt > 1 else sd_b
                    sc_b = float(np.mean(np.var(Cb, axis=1, ddof=1))) if kc > 1 else sd_b
                    b_rels.append(full_rel_est(Tb, Cb, st_b, sc_b))
                r_lo, r_hi = np.percentile(b_rels, [2.5, 97.5])
                c_lo, c_hi = float(np.sqrt(max(0.0, r_lo))), float(np.sqrt(max(0.0, r_hi)))
                out_rows.append([
                    ph, f"{kt}v{kc}", int(ok.sum()), l_rel, round(rel_pt, 4), f"[{r_lo:+.3f}, {r_hi:+.3f}]",
                    l_ceil, round(ceil_pt, 4), f"[{c_lo:.3f}, {c_hi:.3f}]",
                    f"[{min(jk_ident):.3f}, {max(jk_ident):.3f}]" if jk_ident else "N/A",
                    f"[{min(jk_all):.3f}, {max(jk_all):.3f}]" if jk_all else "N/A",
                ])
            df_out = pd.DataFrame(out_rows, columns=[
                "Phenotype", "Design", "n", "Lock_Rel", "Est_Rel", "Boot95_Rel_Unclamped",
                "Lock_Ceil", "Est_Ceil", "Boot95_Ceil", "JK_Identifiable(k>=3)", "JK_AllUnion"
            ])
            print("\n  === [3] Repaired Audit 1 Summary (full_table_mask0) ===")
            print(df_out.to_string(index=False))
