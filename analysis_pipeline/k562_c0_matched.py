#!/usr/bin/env python3
import os, sys, gc, json, argparse, warnings
warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, os.environ.get("N_JOBS", "16"))
import numpy as np, pandas as pd
from scipy import stats

from k562_gate_v3_fixed import (
    MIN_CELLS, HVG, SEEDS,
    build_hgnc_canon, scan, load_sub, slice_cols_safe,
    dx_matched, specific, per_gene_ceilings, mirror_pct, gxg_pct
)


def gxg_jackknife_and_perm(La, Lb, Ga, Gb, order, n_perm=5000, seed=0):
    cols = [c for c in La.columns if c not in set(order)]
    full = gxg_pct(La, Lb, Ga, Gb, order, mask_targets=True)
    n_g = len(order)
    jk = [gxg_pct(La, Lb, Ga, Gb, order[:i] + order[i + 1:], mask_targets=True)["pct"]
          for i in range(n_g)]
    jk = np.asarray(jk, dtype=float)
    jk_se = float(np.sqrt((n_g - 1) / n_g * np.nansum((jk - np.nanmean(jk)) ** 2)))
    ci_lo, ci_hi = float(full["pct"] - 1.96 * jk_se), float(full["pct"] + 1.96 * jk_se)

    L_mat = 0.5 * (np.corrcoef(La.loc[order, cols].values) + np.corrcoef(Lb.loc[order, cols].values))
    G_mat = 0.5 * (np.corrcoef(Ga.loc[order, cols].values) + np.corrcoef(Gb.loc[order, cols].values))
    iu = np.triu_indices(n_g, 1)
    vL = L_mat[iu]
    r_obs = stats.pearsonr(vL, G_mat[iu])[0]
    rng = np.random.default_rng(seed)
    perm_rs = np.array([stats.pearsonr(vL, G_mat[np.ix_(p, p)][iu])[0]
                        for p in (rng.permutation(n_g) for _ in range(n_perm))])
    p_two = float((np.abs(perm_rs) >= abs(r_obs)).mean())
    return dict(**full, jk_se_pct=jk_se, ci95_lo_pct=ci_lo, ci95_hi_pct=ci_hi, perm_p_two_sided=p_two)


def match_1to1_caliper(target_vals, pool_series, rng, caliper=0.06):
    avail = pool_series.dropna().copy()
    matched = []
    for tv in rng.permutation(np.asarray(target_vals, dtype=float)):
        if len(avail) == 0:
            break
        diffs = (avail - tv).abs()
        best_g = diffs.idxmin()
        if diffs.loc[best_g] <= caliper:
            matched.append(best_g)
            avail = avail.drop(index=best_g)
    return sorted(matched)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norman", required=True)
    ap.add_argument("--replogle", required=True)
    ap.add_argument("--essential", required=True)
    ap.add_argument("--gene-info", default="./Homo_sapiens.gene_info.gz")
    ap.add_argument("--v3-ceilings", default="./k562_gate_v3_ceilings.csv")
    ap.add_argument("--out", default="./k562_c0_matched")
    a = ap.parse_args()

    canon = build_hgnc_canon(a.gene_info)
    nmap, _, _, _ = scan(a.norman, canon)
    gmap, gvars, _, _ = scan(a.replogle, canon)
    emap, evars, _, _ = scan(a.essential, canon)

    shared_ng = sorted(set(nmap) & set(gmap))
    print("1. Rebuilding symmetric 3,000-HVG space & cross-direction GxG 95% CIs ...", flush=True)
    XN, labN, gnN, cstatsN = load_sub(a.norman, shared_ng, canon, "Norman")
    XL, labL, gnL, cstatsL = load_sub(a.replogle, shared_ng, canon, "gwps(Norman85)")

    common = sorted(set(gnN) & set(gnL) & gvars & evars)
    gene_space = (cstatsN["var"].reindex(common).rank(ascending=False) +
                  cstatsL["var"].reindex(common).rank(ascending=False)).dropna().sort_values().head(HVG).index.tolist()

    nsN = pd.Series({p: int((labN == p).sum()) for p in shared_ng})
    nsL = pd.Series({p: int((labL == p).sum()) for p in shared_ng})
    pm_ng = pd.concat([nsN, nsL], axis=1).min(1)
    order79 = sorted(pm_ng[pm_ng >= 2 * MIN_CELLS].index)
    nmap79 = {p: int(pm_ng[p]) - (int(pm_ng[p]) % 2) for p in order79}

    XNg = slice_cols_safe(XN, gnN, gene_space)
    XLg = slice_cols_safe(XL, gnL, gene_space)
    del XN, XL
    gc.collect()

    v3_c = pd.read_csv(a.v3_ceilings).rename(columns={"Unnamed: 0": "gene"}).set_index("gene")
    order50 = sorted(v3_c[(v3_c.ceil_lof >= 0.30) & (v3_c.ceil_gof >= 0.30)].index.tolist())

    rng0 = np.random.default_rng(100)
    _, DGa0, DGb0 = dx_matched(XNg, labN, order79, nmap79, rng0, gene_space)
    _, DLa0, DLb0 = dx_matched(XLg, labL, order79, nmap79, rng0, gene_space)
    gx79 = gxg_jackknife_and_perm(specific(DLa0), specific(DLb0), specific(DGa0), specific(DGb0), order79)
    gx50 = gxg_jackknife_and_perm(specific(DLa0), specific(DLb0), specific(DGa0), specific(DGb0), order50)
    print(f"  Cross-dir GxG (all n=79)     : {gx79['pct']:+5.1f}%  95% CI [{gx79['ci95_lo_pct']:+5.1f}%, {gx79['ci95_hi_pct']:+5.1f}%]  perm p={gx79['perm_p_two_sided']:.4f}", flush=True)
    print(f"  Cross-dir GxG (SNR>=0.30 n=50): {gx50['pct']:+5.1f}%  95% CI [{gx50['ci95_lo_pct']:+5.1f}%, {gx50['ci95_hi_pct']:+5.1f}%]  perm p={gx50['perm_p_two_sided']:.4f}", flush=True)
    del XNg, XLg
    gc.collect()

    all_c0_cand = sorted((set(emap) & set(gmap)) - set(order79))
    print(f"\n2. Scanning ALL {len(all_c0_cand):,} shared CRISPRi targets in essential (d6) & gwps (d8) ...", flush=True)
    XE, labE, gnE, _ = load_sub(a.essential, all_c0_cand, canon, "essential(ALL)")
    XW, labW, gnW, _ = load_sub(a.replogle, all_c0_cand, canon, "gwps(ALL)")
    gsp = [g for g in gene_space if g in set(gnE) and g in set(gnW)]
    XEg = slice_cols_safe(XE, gnE, gsp)
    XWg = slice_cols_safe(XW, gnW, gsp)
    del XE, XW
    gc.collect()

    nE = pd.Series({p: int((labE == p).sum()) for p in all_c0_cand})
    nW = pd.Series({p: int((labW == p).sum()) for p in all_c0_cand})
    pm_c0 = pd.concat([nE, nW], axis=1).min(1)
    c0_pool = sorted(pm_c0[pm_c0 >= 2 * MIN_CELLS].index)
    nmap_c0 = {p: min(int(pm_c0[p]), 220) - (min(int(pm_c0[p]), 220) % 2) for p in c0_pool}
    print(f"  Valid C0 pool (>={2*MIN_CELLS} cells in both): {len(c0_pool):,} genes (median cells = {np.median(list(nmap_c0.values())):.0f})", flush=True)

    c_d6_list, c_d8_list, seed_halves = [], [], []
    for s in range(SEEDS):
        rng = np.random.default_rng(300 + s)
        E, Ea, Eb = dx_matched(XEg, labE, c0_pool, nmap_c0, rng, gsp)
        W, Wa, Wb = dx_matched(XWg, labW, c0_pool, nmap_c0, rng, gsp)
        oo = [p for p in c0_pool if p in E.index and p in W.index]
        sE, sEa, sEb = specific(E), specific(Ea), specific(Eb)
        sW, sWa, sWb = specific(W), specific(Wa), specific(Wb)
        c6 = per_gene_ceilings(sEa, sEb, oo)
        c8 = per_gene_ceilings(sWa, sWb, oo)
        c_d6_list.append(c6); c_d8_list.append(c8)
        seed_halves.append((sE, sEa, sEb, sW, sWa, sWb, c6, c8))

    pool_df = pd.DataFrame({
        "ceil_d6": pd.concat(c_d6_list, axis=1).mean(1),
        "ceil_d8": pd.concat(c_d8_list, axis=1).mean(1),
    }).dropna()
    pool_df["ceil_avg"] = 0.5 * (pool_df.ceil_d6 + pool_df.ceil_d8)
    pool_df.to_csv(f"{a.out}_pool_ceilings.csv")
    print(f"  Full C0 pool d8 ceiling deciles [10,25,50,75,90]: {np.percentile(pool_df.ceil_d8, [10, 25, 50, 75, 90]).round(3)}", flush=True)

    def eval_c0_subset(sub_genes):
        same_meds, gxg_vals = [], []
        for (sE, sEa, sEb, sW, sWa, sWb, c6, c8) in seed_halves:
            oo = [g for g in sub_genes if g in sE.index and g in sW.index]
            m0 = mirror_pct(-sE, sW, c6, c8, oo)
            valid = m0[(m0.ceil_lof >= 0.20) & (m0.ceil_gof >= 0.20)].pct.dropna()
            same_meds.append(float(valid.median()) if len(valid) else np.nan)
            gxg_vals.append(gxg_pct(sEa, sEb, sWa, sWb, oo)["pct"])
        return float(np.nanmean(same_meds)), float(np.nanmean(gxg_vals))

    results = {
        "cross_dir_gxg_all79": gx79,
        "cross_dir_gxg_snr50": gx50,
        "c0_pool_n": int(len(pool_df)),
        "matched_c0": {},
        "binned_c0": {},
    }

    print("\n" + "=" * 82)
    print("CEILING-MATCHED C0 (50 random 1-to-1 matched draws, CRISPRi d6 vs d8)")
    print("=" * 82)
    rng_m = np.random.default_rng(2026)
    for label, t_vals in [("all79_target_med0.353", v3_c.loc[order79, "ceil_lof"].values),
                          ("snr50_target_med0.477", v3_c.loc[order50, "ceil_lof"].values)]:
        for match_col in ("ceil_d8", "ceil_avg"):
            s_draws, g_draws, n_draws, med_c8, med_c6 = [], [], [], [], []
            for _ in range(50):
                sub = match_1to1_caliper(t_vals, pool_df[match_col], rng_m, caliper=0.06)
                sm, gx = eval_c0_subset(sub)
                s_draws.append(sm); g_draws.append(gx); n_draws.append(len(sub))
                med_c8.append(float(pool_df.loc[sub, "ceil_d8"].median()))
                med_c6.append(float(pool_df.loc[sub, "ceil_d6"].median()))
            key = f"{label}__{match_col}"
            r_it = dict(
                n_matched_mean=float(np.mean(n_draws)),
                ceil_d6_median=float(np.mean(med_c6)),
                ceil_d8_median=float(np.mean(med_c8)),
                same_gene_pct_mean=float(np.nanmean(s_draws)),
                same_gene_pct_ci95=[float(np.nanpercentile(s_draws, 2.5)), float(np.nanpercentile(s_draws, 97.5))],
                gxg_pct_mean=float(np.nanmean(g_draws)),
                gxg_pct_ci95=[float(np.nanpercentile(g_draws, 2.5)), float(np.nanpercentile(g_draws, 97.5))],
            )
            results["matched_c0"][key] = r_it
            print(f"  {key:32s} | n={r_it['n_matched_mean']:4.1f} (ceil d6/d8 {r_it['ceil_d6_median']:.2f}/{r_it['ceil_d8_median']:.2f}) -> "
                  f"same-gene {r_it['same_gene_pct_mean']:+5.1f}%  "
                  f"GxG {r_it['gxg_pct_mean']:+5.1f}% [{r_it['gxg_pct_ci95'][0]:+5.1f}%, {r_it['gxg_pct_ci95'][1]:+5.1f}%]", flush=True)

    print("\n" + "=" * 82)
    print("STRATIFIED C0 BY CEILING BIN (within-direction CRISPRi d6 vs d8)")
    print("=" * 82)
    for b_name, lo, hi in [("weak_LOF_0.25_0.40", 0.25, 0.40),
                           ("mod_LOF_0.40_0.55", 0.40, 0.55),
                           ("strong_LOF_0.55_1.0", 0.55, 1.01)]:
        sub_b = pool_df[(pool_df.ceil_avg >= lo) & (pool_df.ceil_avg < hi)].index.tolist()
        if len(sub_b) >= 20:
            if len(sub_b) > 150:
                sub_b = sorted(rng_m.choice(sub_b, 150, replace=False).tolist())
            sm, gx = eval_c0_subset(sub_b)
            results["binned_c0"][b_name] = dict(n=len(sub_b), same_gene_pct=sm, gxg_pct=gx)
            print(f"  {b_name:24s} (n={len(sub_b):3d}): same-gene {sm:+5.1f}%  |  GxG {gx:+5.1f}%", flush=True)

    json.dump(results, open(f"{a.out}_summary.json", "w"), indent=2)
    print(f"\nwrote {a.out}_summary.json and {a.out}_pool_ceilings.csv")


if __name__ == "__main__":
    main()
