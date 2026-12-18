#!/usr/bin/env python3
import os, sys, gc, json, argparse, warnings
warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, os.environ.get("N_JOBS", "16"))
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
import anndata as ad

MIN_CELLS = 40          # per half (>= 80 cells in both arms)
MAX_CTRL = 25000
HVG = 3000
SEEDS = 5
CTRL_NAMES = {"control", "ctrl", "non-targeting", "nontargeting", "NT"}


def build_hgnc_canon(path):
    canon = {}
    if not path or not os.path.exists(path):
        print(f"WARNING: no gene_info at {path}; symbols used as-is", flush=True)
        return canon
    gi = pd.read_csv(path, sep="\t", dtype=str,
                     usecols=["Symbol", "Synonyms", "Symbol_from_nomenclature_authority"])
    bad = {"-", "nan", "NaN", ""}
    official = []
    for sym, auth, syn in zip(gi.Symbol.astype(str),
                              gi.Symbol_from_nomenclature_authority.astype(str),
                              gi.Synonyms.astype(str)):
        sym, auth = sym.strip(), auth.strip()
        best = auth if auth not in bad else sym
        if best in bad:
            continue
        canon[best] = best
        canon[sym] = best
        official.append((best, syn.strip()))
    for best, syn in official:
        if syn not in bad:
            for tok in syn.split("|"):
                t = tok.strip()
                if t and t not in bad and t not in canon:
                    canon[t] = best
    print(f"HGNC canonical map: {len(canon):,} entries", flush=True)
    return canon


def map_sym(s, canon):
    s = str(s).strip()
    return canon.get(s, canon.get(s.upper(), s))


def var_symbols(A, canon):
    vn = pd.Index(A.var_names.astype(str))
    if len(vn) and str(vn[0]).startswith("ENSG"):
        for c in ("gene_name", "gene_symbols", "gene_symbol", "feature_name", "Symbol"):
            if c in A.var.columns:
                vn = pd.Index(A.var[c].astype(str))
                break
    return pd.Index([map_sym(g, canon) for g in vn])


def pick_col(obs, names):
    for n in names:
        if n in obs.columns:
            return n
    raise SystemExit(f"none of {names} in obs; have {list(obs.columns)[:40]}")


def split_targets(s, canon):
    s = str(s).strip()
    if s in CTRL_NAMES:
        return []
    for sep in ("_", "+"):
        if sep in s:
            return [map_sym(t.strip(), canon) for t in s.split(sep)
                    if t.strip() and t.strip() not in CTRL_NAMES]
    return [map_sym(s, canon)]


def lognorm_sparse(X):
    X = sp.csr_matrix(X, dtype=np.float32).copy()
    if X.nnz:
        smp = X.data[:min(50000, X.nnz)]
        if float(X.data.max()) < 25.0 and not np.allclose(smp, np.round(smp), atol=1e-3):
            return X
    tot = np.asarray(X.sum(1)).ravel()
    tot[tot == 0] = 1.0
    X = X.multiply((1e4 / tot)[:, None]).tocsr()
    np.log1p(X.data, out=X.data)
    return X


def sb(r):
    return 2.0 * r / (1.0 + r) if (np.isfinite(r) and r > -1.0) else np.nan


def ceil_of(r):
    s = sb(r)
    return float(np.sqrt(max(s, 0.0))) if np.isfinite(s) else np.nan


def slice_cols_safe(Xs, gn, target_genes):
    pos_map = {}
    for idx_i, g in enumerate(gn):
        if g not in pos_map:
            pos_map[g] = idx_i
    return Xs[:, [pos_map[g] for g in target_genes]]


def dx_matched(Xs, labels, perts, n_map, rng, genes):
    ctrl = np.where(labels == "__control__")[0]
    cp = rng.permutation(ctrl)
    ch = len(cp) // 2
    muA = np.asarray(Xs[cp[:ch]].mean(0)).ravel()
    muB = np.asarray(Xs[cp[ch:2 * ch]].mean(0)).ravel()
    mu = np.asarray(Xs[ctrl].mean(0)).ravel()
    F, A, B = {}, {}, {}
    for p in perts:
        nu = int(n_map if isinstance(n_map, (int, np.integer)) else n_map[p])
        nu -= nu % 2
        idx = np.where(labels == p)[0]
        if nu < 2 * MIN_CELLS or len(idx) < nu:
            continue
        h = nu // 2
        s = rng.choice(idx, nu, replace=False)
        F[p] = np.asarray(Xs[s].mean(0)).ravel() - mu
        A[p] = np.asarray(Xs[s[:h]].mean(0)).ravel() - muA
        B[p] = np.asarray(Xs[s[h:2 * h]].mean(0)).ravel() - muB
    to_df = lambda d: pd.DataFrame(d, index=genes).T
    return to_df(F), to_df(A), to_df(B)


def specific(D):
    return D.sub(D.mean(0), axis=1)


def per_gene_ceilings(A, B, order, mask_cis=True):
    cols = A.columns
    out = {}
    for g in order:
        keep = (cols != g) if (mask_cis and g in cols) else np.ones(len(cols), bool)
        out[g] = ceil_of(stats.pearsonr(A.loc[g, keep].values, B.loc[g, keep].values)[0])
    return pd.Series(out)


def mirror_pct(DL, DG, cL, cG, order, mask_cis=True):
    cols = DL.columns
    rows = []
    for g in order:
        keep = (cols != g) if (mask_cis and g in cols) else np.ones(len(cols), bool)
        r = stats.pearsonr(-DL.loc[g, keep].values, DG.loc[g, keep].values)[0]
        jc = cL.get(g, np.nan) * cG.get(g, np.nan)
        rows.append(dict(gene=g, r_mirror=float(r), ceil_lof=float(cL.get(g, np.nan)),
                         ceil_gof=float(cG.get(g, np.nan)), joint=float(jc),
                         pct=float(100.0 * r / jc) if jc and jc > 0 else np.nan))
    return pd.DataFrame(rows)


def gxg_vec(D, order, cols):
    C = np.corrcoef(D.loc[order, cols].values)
    iu = np.triu_indices(C.shape[0], 1)
    return C[iu]


def gxg_pct(La, Lb, Ga, Gb, order, mask_targets=True):
    if len(order) < 6:
        return dict(r=np.nan, ceil_lof=np.nan, ceil_gof=np.nan, joint=np.nan, pct=np.nan, n_pairs=0, n_features=0)
    cols = [c for c in La.columns if c not in set(order)] if mask_targets else list(La.columns)
    v1a, v1b = gxg_vec(La, order, cols), gxg_vec(Lb, order, cols)
    v2a, v2b = gxg_vec(Ga, order, cols), gxg_vec(Gb, order, cols)
    c1 = ceil_of(stats.pearsonr(v1a, v1b)[0])
    c2 = ceil_of(stats.pearsonr(v2a, v2b)[0])
    r = stats.pearsonr(0.5 * (v1a + v1b), 0.5 * (v2a + v2b))[0]
    jc = c1 * c2
    return dict(r=float(r), ceil_lof=float(c1), ceil_gof=float(c2),
                joint=float(jc), pct=float(100.0 * r / jc) if jc > 0 else np.nan,
                n_pairs=int(len(v1a)), n_features=len(cols))


def scan(path, canon):
    B = ad.read_h5ad(path, backed="r")
    col = pick_col(B.obs, ["perturbation", "gene", "condition", "perturbation_name"])
    raw = B.obs[col].astype(str).values
    ctl = np.isin(raw, list(CTRL_NAMES))
    m = {}
    for x in pd.unique(raw[~ctl]):
        t = split_targets(x, canon)
        if len(t) == 1:
            m.setdefault(t[0], set()).add(x)
    vs = set(var_symbols(B, canon))
    n = int(B.n_obs)
    cnt = pd.Series(raw[~ctl]).value_counts()
    per_target = {cg: int(sum(cnt.get(r, 0) for r in rawnames)) for cg, rawnames in m.items()}
    if getattr(B, "file", None) is not None:
        try: B.file.close()
        except Exception: pass
    del B
    return m, vs, n, pd.Series(per_target)


def load_sub(path, want, canon, label=""):
    B = ad.read_h5ad(path, backed="r")
    col = pick_col(B.obs, ["perturbation", "gene", "condition", "perturbation_name"])
    raw = B.obs[col].astype(str).values
    ctl = np.isin(raw, list(CTRL_NAMES))
    w = set(want)
    r2c = {}
    for x in pd.unique(raw[~ctl]):
        t = split_targets(x, canon)
        if len(t) == 1 and t[0] in w:
            r2c[x] = t[0]
    sel = np.isin(raw, list(r2c)) | ctl
    ci = np.where(ctl)[0]
    rng = np.random.default_rng(0)
    if len(ci) > MAX_CTRL:
        sel[rng.choice(ci, len(ci) - MAX_CTRL, replace=False)] = False
    idx = np.where(sel)[0]
    print(f"  {label}: {len(idx):,} of {B.n_obs:,} cells, "
          f"{len(r2c)} raw labels -> {len(set(r2c.values()))} targets", flush=True)
    K = B[idx].to_memory()
    if getattr(B, "file", None) is not None:
        try: B.file.close()
        except Exception: pass
    del B
    lab = np.array(["__control__" if c else r2c.get(x, "?")
                    for x, c in zip(raw[idx], ctl[idx])], dtype=object)
    rk = K.raw.X if K.raw is not None else K.layers.get("counts", K.X)
    Xs = lognorm_sparse(rk)
    gn = var_symbols(K, canon)
    cmask = (lab == "__control__")
    cmean_arr = np.asarray(Xs[cmask].mean(0)).ravel()
    cdet_arr = np.asarray((Xs[cmask] > 0).mean(0)).ravel()
    cvar_arr = np.asarray(Xs[cmask].power(2).mean(0)).ravel() - cmean_arr ** 2
    ctrl_stats = pd.DataFrame({"mean": cmean_arr, "det": cdet_arr, "var": cvar_arr}, index=gn).groupby(level=0).max()
    del K, rk
    gc.collect()
    return Xs, lab, gn, ctrl_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norman", required=True)
    ap.add_argument("--replogle", required=True)
    ap.add_argument("--essential", required=True)
    ap.add_argument("--gene-info", default="./Homo_sapiens.gene_info.gz")
    ap.add_argument("--out", default="k562_gate_v3")
    ap.add_argument("--c0-max", type=int, default=300)
    a = ap.parse_args()
    R = {}
    canon = build_hgnc_canon(a.gene_info)

    print("scanning obs of all three files ...", flush=True)
    nmap, nvars, n_norm, n_per_norm = scan(a.norman, canon)
    gmap, gvars, n_gw, n_per_gw = scan(a.replogle, canon)
    emap, evars, n_es, n_per_es = scan(a.essential, canon)
    print(f"  Norman    {n_norm:,} cells | {len(nmap):,} singleton targets")
    print(f"  gwps      {n_gw:,} cells | {len(gmap):,} targets")
    print(f"  essential {n_es:,} cells | {len(emap):,} targets", flush=True)

    norm_singles = sorted(nmap)
    shared = sorted(set(norm_singles) & set(gmap))
    absent = sorted(set(norm_singles) - set(gmap))
    R.update(t1_n_singletons=len(norm_singles), t1_absent=len(absent),
             t1_frac_absent=len(absent) / max(len(norm_singles), 1))
    print(f"\nNorman singletons {len(norm_singles)} | in gwps {len(shared)} | "
          f"absent {len(absent)} ({100*R['t1_frac_absent']:.1f}%)")
    print(f"  absent: {absent}")

    print("\nloading arms ...", flush=True)
    XN, labN, gnN, cstatsN = load_sub(a.norman, shared, canon, "Norman(CRISPRa)")
    XL, labL, gnL, cstatsL = load_sub(a.replogle, shared, canon, "gwps(CRISPRi)")

    # Save FULL-GENOME baseline expression BEFORE slicing to top-3,000 HVGs!
    base_full_N = cstatsN["mean"]
    det_full_N = cstatsN["det"]
    base_full_L = cstatsL["mean"]

    # ---- FIX 1: perturbation-blind, symmetric gene space ----
    common = sorted(set(gnN) & set(gnL) & gvars & evars)
    rN = cstatsN["var"].reindex(common).rank(ascending=False)
    rL = cstatsL["var"].reindex(common).rank(ascending=False)
    gene_space = (rN + rL).dropna().sort_values().head(HVG).index.tolist()
    print(f"\nFIX 1  gene space: top {len(gene_space)} by MEAN RANK of variance in "
          f"each study's\n       own control cells (perturbation-blind, symmetric)")
    R["gene_space_n"] = len(gene_space)

    # ---- FIX 2: per-gene pairwise 1:1 matched n_g AND global fixed n_use ----
    nsN = pd.Series({p: int((labN == p).sum()) for p in shared})
    nsL = pd.Series({p: int((labL == p).sum()) for p in shared})
    pair_min = pd.concat([nsN, nsL], axis=1).min(1)
    order0 = sorted(pair_min[pair_min >= 2 * MIN_CELLS].index)
    n_map_per_gene = {p: int(pair_min[p]) - (int(pair_min[p]) % 2) for p in order0}
    n_use_global = int(pair_min.loc[order0].min()) if order0 else 0
    n_use_global -= n_use_global % 2

    print(f"FIX 2  cells/perturbation: Norman median {nsN.loc[order0].median():.0f}, "
          f"CRISPRi median {nsL.loc[order0].median():.0f}")
    print(f"       -> PRIMARY: per-gene pairwise 1:1 matched n_g = min(n_N[g], n_L[g]) "
          f"(median n_g = {np.median(list(n_map_per_gene.values())):.0f}, range {min(n_map_per_gene.values())}..{max(n_map_per_gene.values())}), {SEEDS} seeds")
    print(f"       -> SENSITIVITY: global fixed n_use = {n_use_global} across all {len(order0)} perturbations", flush=True)
    R.update(n_use_global=n_use_global,
             n_use_per_gene_median=float(np.median(list(n_map_per_gene.values()))) if order0 else 0,
             n_perturbations=len(order0),
             cells_norman_median=float(nsN.loc[order0].median()),
             cells_crispri_median=float(nsL.loc[order0].median()))
    if len(order0) < 20 or n_use_global < 2 * MIN_CELLS:
        print("NOT ENOUGH MATCHED DATA -- stop.")
        json.dump(R, open(f"{a.out}_summary.json", "w"), indent=2)
        return

    XNg = slice_cols_safe(XN, gnN, gene_space)
    XLg = slice_cols_safe(XL, gnL, gene_space)
    del XN, XL
    gc.collect()

    def run_arm_seeds(n_spec, tag_print):
        acc_list = []
        for s in range(SEEDS):
            rng = np.random.default_rng(100 + s)
            DG, DGa, DGb = dx_matched(XNg, labN, order0, n_spec, rng, gene_space)
            DL, DLa, DLb = dx_matched(XLg, labL, order0, n_spec, rng, gene_space)
            order = [p for p in order0 if p in DG.index and p in DL.index]
            sDL, sDLa, sDLb = specific(DL), specific(DLa), specific(DLb)
            sDG, sDGa, sDGb = specific(DG), specific(DGa), specific(DGb)
            cL = per_gene_ceilings(sDLa, sDLb, order)
            cG = per_gene_ceilings(sDGa, sDGb, order)
            mir = mirror_pct(sDL, sDG, cL, cG, order)
            gg_all = gxg_pct(sDLa, sDLb, sDGa, sDGb, order)
            hi_ord = [p for p in order if cL.get(p, 0) >= 0.30 and cG.get(p, 0) >= 0.30]
            gg_hi = gxg_pct(sDLa, sDLb, sDGa, sDGb, hi_ord)
            acc_list.append(dict(seed=s, order=order, cL=cL, cG=cG, mir=mir, gg_all=gg_all, gg_hi=gg_hi))
            if tag_print:
                print(f"  [{tag_print}] seed {s}: n={len(order)}  ceil_lof med {cL.median():.3f}  "
                      f"ceil_gof med {cG.median():.3f}  "
                      f"mirror(>=.30, n={len(hi_ord)}) {mir[(mir.ceil_lof>=.3)&(mir.ceil_gof>=.3)].pct.median():+.1f}%  "
                      f"GxG(all) {gg_all['pct']:+.1f}%  GxG(>=.30) {gg_hi['pct']:+.1f}%", flush=True)
        return acc_list

    print("\nRunning 5 seeds (per-gene pairwise 1:1 matched n_g) ...", flush=True)
    acc = run_arm_seeds(n_map_per_gene, "per-gene n_g")
    print("\nRunning 5 seeds (global fixed n_use sensitivity) ...", flush=True)
    acc_glob = run_arm_seeds(n_use_global, "global n_use")

    # ---- RESULT 1: reliability asymmetry ----
    print("\n" + "=" * 78)
    print("RESULT 1  reliability asymmetry on the SAME genes, 1:1 matched cells, symmetric HVGs")
    print("=" * 78)
    cLm = pd.concat([x["cL"] for x in acc], axis=1).mean(1)
    cGm = pd.concat([x["cG"] for x in acc], axis=1).mean(1)
    both = pd.concat([cLm.rename("ceil_lof"), cGm.rename("ceil_gof")], axis=1).dropna()
    w = stats.wilcoxon(both.ceil_gof, both.ceil_lof, alternative="greater")

    cLm_gl = pd.concat([x["cL"] for x in acc_glob], axis=1).mean(1)
    cGm_gl = pd.concat([x["cG"] for x in acc_glob], axis=1).mean(1)
    both_gl = pd.concat([cLm_gl.rename("ceil_lof"), cGm_gl.rename("ceil_gof")], axis=1).dropna()

    print(f"  [Per-gene 1:1 matched, med n_g={R['n_use_per_gene_median']:.0f}]")
    print(f"    CRISPRi (LOF)  ceiling median {both.ceil_lof.median():.3f}   >=0.30: {(both.ceil_lof>=.3).sum()}/{len(both)}")
    print(f"    CRISPRa (GOF)  ceiling median {both.ceil_gof.median():.3f}   >=0.30: {(both.ceil_gof>=.3).sum()}/{len(both)}")
    print(f"    ratio of medians {both.ceil_gof.median()/max(both.ceil_lof.median(),1e-9):.2f}x   paired Wilcoxon GOF>LOF p = {w.pvalue:.3g}")
    print(f"  [Global fixed n_use={n_use_global} sensitivity]")
    print(f"    CRISPRi med {both_gl.ceil_lof.median():.3f} vs CRISPRa med {both_gl.ceil_gof.median():.3f} "
          f"(ratio {both_gl.ceil_gof.median()/max(both_gl.ceil_lof.median(),1e-9):.2f}x)")

    R.update(ceil_lof_median=float(both.ceil_lof.median()),
             ceil_gof_median=float(both.ceil_gof.median()),
             ceil_ratio=float(both.ceil_gof.median() / max(both.ceil_lof.median(), 1e-9)),
             ceil_wilcoxon_p=float(w.pvalue),
             ceil_lof_global_n_median=float(both_gl.ceil_lof.median()),
             ceil_gof_global_n_median=float(both_gl.ceil_gof.median()))

    # ---- FIXED NEW TEST: baseline expression across ALL genes vs ceiling ----
    both["base_norman_ctrl"] = base_full_N.reindex(both.index)
    both["det_norman_ctrl"] = det_full_N.reindex(both.index)
    both["base_replogle_ctrl"] = base_full_L.reindex(both.index)
    both.to_csv(f"{a.out}_ceilings.csv")

    j = both.dropna(subset=["base_norman_ctrl"]).copy()
    if len(j) >= 15:
        rl = stats.spearmanr(j.base_norman_ctrl, j.ceil_lof)
        rg = stats.spearmanr(j.base_norman_ctrl, j.ceil_gof)
        print(f"\n  target's own baseline K562 expression vs its ceiling (ALL {len(j)}/{len(both)} targets retained!):")
        print(f"    vs CRISPRi ceiling  rho {rl.statistic:+.3f}  p {rl.pvalue:.3g}")
        print(f"    vs CRISPRa ceiling  rho {rg.statistic:+.3f}  p {rg.pvalue:.3g}")
        low_q = j[j.det_norman_ctrl < 0.05]
        hi_q = j[j.det_norman_ctrl >= 0.25]
        if len(low_q) >= 3 and len(hi_q) >= 3:
            print(f"    lowly detected (<5% cells, n={len(low_q):2d}): CRISPRi ceil med {low_q.ceil_lof.median():.3f} vs CRISPRa {low_q.ceil_gof.median():.3f}")
            print(f"    well detected (>=25% cells, n={len(hi_q):2d}): CRISPRi ceil med {hi_q.ceil_lof.median():.3f} vs CRISPRa {hi_q.ceil_gof.median():.3f}")
        R.update(n_base_corr=int(len(j)),
                 rho_base_ceil_lof=float(rl.statistic), p_base_ceil_lof=float(rl.pvalue),
                 rho_base_ceil_gof=float(rg.statistic), p_base_ceil_gof=float(rg.pvalue))

    # ---- RESULT 2: cross-direction transfer + sign-heterogeneity breakdown ----
    print("\n" + "=" * 78)
    print("RESULT 2  cross-direction transfer, specific dx, trans-only")
    print("=" * 78)
    mir_all = pd.concat([x["mir"] for x in acc]).groupby("gene").mean(numeric_only=True).reset_index()
    print(f"  {'SNR filter':28s} {'n':>4s} {'mirror med':>11s} {'<0% (same-sign)':>17s} {'>=50% (rheostat)':>18s}")
    sweep = {}
    for lab, th in [("all rows", 0.0), ("both ceilings >= 0.20", .20),
                    ("both ceilings >= 0.30", .30), ("both ceilings >= 0.40", .40),
                    ("both ceilings >= 0.50", .50)]:
        f = mir_all[(mir_all.ceil_lof >= th) & (mir_all.ceil_gof >= th)] if th > 0 else mir_all
        v = f.pct.dropna()
        neg_f = 100.0 * (v < 0).mean() if len(v) else np.nan
        pos50_f = 100.0 * (v >= 50).mean() if len(v) else np.nan
        sweep[lab] = (int(len(v)), float(v.median()) if len(v) else np.nan)
        print(f"  {lab:28s} {len(v):4d} {v.median():+10.1f}% {neg_f:15.1f}% {pos50_f:16.1f}%")
    R["mirror_sweep"] = sweep

    ggp_all = float(np.nanmean([x["gg_all"]["pct"] for x in acc]))
    ggp_hi = float(np.nanmean([x["gg_hi"]["pct"] for x in acc]))
    ggr_hi = float(np.nanmean([x["gg_hi"]["r"] for x in acc]))
    ggj_hi = float(np.nanmean([x["gg_hi"]["joint"] for x in acc]))
    print(f"\n  G x G geometry transfer (all {len(order0)} targets)            -> {ggp_all:+.1f}%")
    print(f"  G x G geometry transfer (both ceilings >= 0.30)  r={ggr_hi:+.3f}, joint={ggj_hi:.3f} -> {ggp_hi:+.1f}%")
    R.update(gxg_pct_all=ggp_all, gxg_pct_snr30=ggp_hi, gxg_r_snr30=ggr_hi, gxg_joint_snr30=ggj_hi)
    mir_all.to_csv(f"{a.out}_mirror_specific_trans_only.csv", index=False)

    # ---- FIX 4: gene-set-matched C0 ----
    print("\n" + "=" * 78)
    print("C0  within-direction control (CRISPRi essential d6 vs CRISPRi gwps d8)")
    print("=" * 78)
    matched = sorted(set(order0) & set(emap))
    print(f"  (a) GENE-SET-MATCHED: {len(matched)} of the {len(order0)} Norman-shared targets are ALSO in Replogle essential.", flush=True)
    for tag, want, lbl in [("matched", matched, "C0 matched"),
                           ("essential", sorted(set(emap) & set(gmap))[:a.c0_max], "C0 broad")]:
        if len(want) < 8:
            print(f"      {lbl}: only {len(want)} genes, skipped")
            continue
        XE, labE, gnE, _ = load_sub(a.essential, want, canon, f"{lbl}/essential")
        XW, labW, gnW, _ = load_sub(a.replogle, want, canon, f"{lbl}/gwps")
        gsp = [g for g in gene_space if g in set(gnE) and g in set(gnW)]
        XEg = slice_cols_safe(XE, gnE, gsp)
        XWg = slice_cols_safe(XW, gnW, gsp)
        del XE, XW
        gc.collect()
        nE = pd.Series({p: int((labE == p).sum()) for p in want})
        nW = pd.Series({p: int((labW == p).sum()) for p in want})
        pm = pd.concat([nE, nW], axis=1).min(1)
        o0 = sorted(pm[pm >= 2 * MIN_CELLS].index)
        if len(o0) < 8:
            print(f"      {lbl}: only {len(o0)} genes with >= {2*MIN_CELLS} cells, skipped")
            continue
        nmap_c0 = {p: int(pm[p]) - (int(pm[p]) % 2) for p in o0}
        mp, gp, ce_med, cw_med = [], [], [], []
        for s in range(SEEDS):
            rng = np.random.default_rng(200 + s)
            E, Ea, Eb = dx_matched(XEg, labE, o0, nmap_c0, rng, gsp)
            W, Wa, Wb = dx_matched(XWg, labW, o0, nmap_c0, rng, gsp)
            oo = [p for p in o0 if p in E.index and p in W.index]
            sE, sEa, sEb = specific(E), specific(Ea), specific(Eb)
            sW, sWa, sWb = specific(W), specific(Wa), specific(Wb)
            c1 = per_gene_ceilings(sEa, sEb, oo)
            c2 = per_gene_ceilings(sWa, sWb, oo)
            ce_med.append(c1.median()); cw_med.append(c2.median())
            m0 = mirror_pct(-sE, sW, c1, c2, oo)
            sub_m0 = m0[(m0.ceil_lof >= .3) & (m0.ceil_gof >= .3)]
            mp.append(sub_m0.pct.median() if len(sub_m0) else np.nan)
            hi_oo = [p for p in oo if c1.get(p, 0) >= 0.30 and c2.get(p, 0) >= 0.30]
            gp.append(gxg_pct(sEa, sEb, sWa, sWb, hi_oo if len(hi_oo) >= 8 else oo)["pct"])
        print(f"      {lbl:12s} n={len(o0):3d} (med cells {np.median(list(nmap_c0.values())):.0f}) | "
              f"ceil d6/d8 {np.nanmean(ce_med):.2f}/{np.nanmean(cw_med):.2f} | "
              f"same-gene(>=.30) {np.nanmean(mp):+.1f}% | G x G {np.nanmean(gp):+.1f}%")
        R[f"c0_{tag}_same_gene_pct"] = float(np.nanmean(mp))
        R[f"c0_{tag}_gxg_pct"] = float(np.nanmean(gp))
        R[f"c0_{tag}_n"] = int(len(o0))
        del XEg, XWg
        gc.collect()

    print("\n" + "=" * 78)
    print("SUMMARY METRICS FOR DECISION")
    print("=" * 78)
    pri = sweep.get("both ceilings >= 0.30", (0, np.nan))[1]
    c0_m_same = R.get("c0_matched_same_gene_pct", R.get("c0_essential_same_gene_pct", np.nan))
    c0_m_gxg = R.get("c0_matched_gxg_pct", R.get("c0_essential_gxg_pct", np.nan))
    print(f"  1. Within-CRISPRi C0:       same-gene {c0_m_same:+.1f}% | G x G {c0_m_gxg:+.1f}%")
    print(f"  2. Cross-direction (>=.30): mirror    {pri:+.1f}% | G x G {ggp_hi:+.1f}%")
    print(f"  3. Baseline expr gating:    rho(base, ceil_LOF) = {R.get('rho_base_ceil_lof', np.nan):+.3f} (p={R.get('p_base_ceil_lof', np.nan):.2g}) "
          f"vs rho(base, ceil_GOF) = {R.get('rho_base_ceil_gof', np.nan):+.3f} (p={R.get('p_base_ceil_gof', np.nan):.2g})")
    print(f"  4. Ceiling ratio (NOTE: Norman 85 are CRISPRa-selected): {R.get('ceil_ratio', np.nan):.2f}x (p={R.get('ceil_wilcoxon_p', np.nan):.2g})")

    json.dump({k: (None if isinstance(v, float) and not np.isfinite(v) else v)
               for k, v in R.items()}, open(f"{a.out}_summary.json", "w"), indent=2, default=str)
    print(f"\nwrote {a.out}_summary.json, {a.out}_ceilings.csv, {a.out}_mirror_specific_trans_only.csv")


if __name__ == "__main__":
    main()
