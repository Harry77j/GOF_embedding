#!/usr/bin/env python3
import argparse, gc, json, os, sys, warnings
warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, os.environ.get("N_JOBS", "24"))

import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

DRUGS = ["TAS102", "Etoposide", "Doxorubicin", "FdU", "Carboplatin", "Cisplatin", "5FU", "MitomycinC"]
CON   = ["loglen", "gc", "abund", "sil"]
ALPHAS = np.logspace(-3, 10, 14)
MODEL = "google/cellgemma-e4b"


def build_symbol_candidates(gene_info_path):
    sym_to_cands = {}
    if not gene_info_path or not os.path.exists(gene_info_path):
        return sym_to_cands
    gi = pd.read_csv(gene_info_path, sep="\t", dtype=str,
                     usecols=["Symbol", "Synonyms", "Symbol_from_nomenclature_authority"])
    bad = {"-", "nan", "NaN", ""}
    for sym, auth, syn in zip(gi.Symbol.astype(str),
                              gi.Symbol_from_nomenclature_authority.astype(str),
                              gi.Synonyms.astype(str)):
        sym, auth = sym.strip(), auth.strip()
        best = auth if auth not in bad else sym
        if best in bad:
            continue
        syns = [t.strip() for t in syn.split("|") if t.strip() and t.strip() not in bad] if syn not in bad else []
        ordered = list(dict.fromkeys([best, sym] + syns))
        for key in ordered:
            ku = key.upper()
            if ku not in sym_to_cands:
                sym_to_cands[ku] = ordered
    return sym_to_cands


def load_hf_tokenizer_vocab(repo_id):
    from huggingface_hub import hf_hub_download
    tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
    tj = json.load(open(tok_path, "r", encoding="utf-8"))
    vocab = {}
    if "model" in tj and isinstance(tj["model"], dict) and "vocab" in tj["model"]:
        vocab.update(tj["model"]["vocab"])
    added = {}
    for item in tj.get("added_tokens", []):
        if isinstance(item, dict) and "content" in item and "id" in item:
            vocab[item["content"]] = int(item["id"])
            added[item["content"]] = int(item["id"])
    print(f"[vocab] loaded {tok_path}: total vocab={len(vocab):,}, added_tokens={len(added):,}", flush=True)
    return vocab, added


def discover_gene_token_map(vocab, added, bogo_syms, sym_cands):
    probes = ["TP53", "EGFR", "MYC", "BRCA1", "GPNMB", "KRAS", "BCL2", "OR51E2", "KRT80", "GAPDH"]
    candidate_templates = ["%s", "▁%s", "_%s", "<%s>", "[%s]", "<|%s|>", "<gene:%s>", "[GENE:%s]", "GENE_%s", "<gene>%s"]
    for sa in (list(added.keys())[:5000] if added else []):
        for pr in ("TP53", "EGFR", "MYC", "GPNMB", "A1BG", "ZZEF1"):
            if pr in sa and len(sa) <= len(pr) + 16:
                tpl = sa.replace(pr, "%s", 1)
                if tpl not in candidate_templates:
                    candidate_templates.insert(0, tpl)

    best_pool_name, best_pool, best_tpl, best_hits = "vocab", vocab, None, 0
    pools = [("added_tokens", added), ("full_vocab", vocab)] if len(added) >= 5000 else [("full_vocab", vocab), ("added_tokens", added)]
    for pool_nm, pool in pools:
        for tpl in candidate_templates:
            n_hit = sum(1 for s in set(bogo_syms) if (tpl % s) in pool)
            if n_hit > best_hits:
                best_hits, best_tpl, best_pool, best_pool_name = n_hit, tpl, pool, pool_nm

    print(f"[vocab] sample added_tokens (first 15): {list(added.keys())[:15]}", flush=True)
    print(f"[vocab] selected pool='{best_pool_name}', template={best_tpl!r} -> direct BOGO hits={best_hits:,}/{len(set(bogo_syms)):,}", flush=True)
    if best_tpl is None or best_hits < 1000:
        sys.exit(f"ERROR: Could not match >=1,000 dedicated gene tokens (best={best_hits}).")

    print(f"[vocab] probe token IDs: {{p: best_pool.get(best_tpl % p) for p in probes}}" if False else
          f"[vocab] probe token IDs: { {p: best_pool.get(best_tpl % p) for p in probes} }", flush=True)

    sym2id, n_alias_rescued, missing = {}, 0, []
    for s in sorted(set(bogo_syms)):
        s_clean = str(s).strip()
        cands = list(dict.fromkeys([s_clean, s_clean.upper()] + sym_cands.get(s_clean.upper(), [])))
        tid, used_alias = None, False
        for idx_c, c in enumerate(cands):
            key = best_tpl % c
            if key in best_pool:
                tid = int(best_pool[key])
                used_alias = (idx_c > 1)
                break
        if tid is not None:
            sym2id[s_clean] = tid
            if used_alias:
                n_alias_rescued += 1
        else:
            missing.append(s_clean)

    print(f"[vocab] resolved {len(sym2id):,}/{len(set(bogo_syms)):,} unique BOGO symbols "
          f"(HGNC-alias rescued={n_alias_rescued:,}, unresolved={len(missing):,}; sample missing={missing[:10]})", flush=True)
    return sym2id, best_tpl


def load_input_embedding_shard(repo_id, max_needed_id):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    shard_file, tensor_key = None, None
    try:
        idx_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json")
        wmap = json.load(open(idx_path))["weight_map"]
        cand_keys = [k for k in wmap if ("embed_tokens.weight" in k or "tok_embeddings.weight" in k or "wte.weight" in k)
                     and not any(x in k.lower() for x in ("vision", "audio", "image", "patch"))]
        if not cand_keys:
            cand_keys = [k for k in wmap if "embed" in k.lower() and k.endswith(".weight")]
        print(f"[weights] candidate embedding keys in index: {cand_keys}", flush=True)
        cand_keys.sort(key=lambda k: (0 if "language_model" in k or k == "model.embed_tokens.weight" else 1, len(k)))
        tensor_key = cand_keys[0]
        shard_file = wmap[tensor_key]
    except Exception:
        shard_file = "model.safetensors"

    print(f"[weights] downloading single shard '{shard_file}' for tensor '{tensor_key}' ...", flush=True)
    local_shard = hf_hub_download(repo_id=repo_id, filename=shard_file)
    with safe_open(local_shard, framework="pt", device="cpu") as f:
        if tensor_key is None:
            keys = sorted([k for k in f.keys() if "embed" in k.lower() and k.endswith(".weight")], key=len)
            tensor_key = keys[0]
        E_pt = f.get_tensor(tensor_key)
        print(f"[weights] loaded '{tensor_key}' shape={tuple(E_pt.shape)}, dtype={E_pt.dtype}", flush=True)
        if E_pt.shape[0] <= max_needed_id:
            sys.exit(f"ERROR: Embedding rows {E_pt.shape[0]} <= max token id {max_needed_id}!")
        return E_pt.float().numpy()


def ridge_inner_pearson(Xtr, ytr, gtr, Xte):
    folds = []
    for itr, ite in GroupKFold(3).split(Xtr, ytr, gtr):
        sc = StandardScaler().fit(Xtr[itr])
        Xi, Xe = sc.transform(Xtr[itr]), sc.transform(Xtr[ite])
        my = ytr[itr].mean()
        U, s_, Vt = np.linalg.svd(Xi, full_matrices=False)
        folds.append((Xe @ Vt.T, s_, U.T @ (ytr[itr] - my), my, ytr[ite]))
    ba, bs = ALPHAS[0], -2.0
    for a in ALPHAS:
        v = float(np.nanmean([stats.pearsonr(XVt @ ((s_ / (s_ * s_ + a)) * Uy) + my, yv)[0]
                              for XVt, s_, Uy, my, yv in folds]))
        if v > bs:
            bs, ba = v, a
    sc = StandardScaler().fit(Xtr)
    Xf, Xt, my = sc.transform(Xtr), sc.transform(Xte), ytr.mean()
    U, s_, Vt = np.linalg.svd(Xf, full_matrices=False)
    return Xt @ (Vt.T @ ((s_ / (s_ * s_ + ba)) * (U.T @ (ytr - my)))) + my


def eval_stagewise_infold_pca(Xc, A_raw, y, g, ceil, npc=64):
    pc, po, pr, pb, yr_oof = [np.zeros(len(y)) for _ in range(5)]
    for tr, te in GroupKFold(5).split(Xc, y, g):
        sc_a = StandardScaler().fit(A_raw[tr])
        pca = PCA(min(npc, A_raw.shape[1], len(tr) - 1), random_state=0).fit(sc_a.transform(A_raw[tr]))
        Xstr, Xste = pca.transform(sc_a.transform(A_raw[tr])), pca.transform(sc_a.transform(A_raw[te]))

        pc[te] = ridge_inner_pearson(Xc[tr], y[tr], g[tr], Xc[te])
        po[te] = ridge_inner_pearson(Xstr, y[tr], g[tr], Xste)

        Mtr = np.column_stack([np.ones(len(tr)), Xc[tr]])
        Mte = np.column_stack([np.ones(len(te)), Xc[te]])
        b_ols, *_ = np.linalg.lstsq(Mtr, y[tr], rcond=None)
        yr_tr, yr_te = y[tr] - Mtr @ b_ols, y[te] - Mte @ b_ols
        yr_oof[te] = yr_te
        pr[te] = ridge_inner_pearson(Xstr, yr_tr, g[tr], Xste)
        pb[te] = pc[te] + pr[te]

    pct_fn = lambda pred, yt: 100.0 * float(stats.pearsonr(pred, yt)[0]) / ceil
    c_v, b_v, o_v, r_v = pct_fn(pc, y), pct_fn(pb, y), pct_fn(po, y), pct_fn(pr, yr_oof)
    return c_v, b_v, b_v - c_v, o_v, r_v


def run_mode_table(a, d, ceil_map):
    sym_cands = build_symbol_candidates(a.gene_info)
    sym_col = "Gene_Symbol" if "Gene_Symbol" in d.columns else "sym"

    npz_cache = os.path.join(a.out, "cellgemma_gene_tokens.npz")
    if os.path.exists(npz_cache):
        print(f"[table] reusing cached token embeddings: {npz_cache}", flush=True)
        z = np.load(npz_cache, allow_pickle=True)
        EMB = {str(s): z["emb"][i].astype(np.float64) for i, s in enumerate(z["syms"])}
        tpl_used = str(z["template"]) if "template" in z else "cached"
    else:
        vocab, added = load_hf_tokenizer_vocab(a.model)
        sym2id, tpl_used = discover_gene_token_map(vocab, added, d[sym_col].astype(str).values, sym_cands)
        E_all = load_input_embedding_shard(a.model, max(sym2id.values()))
        os.makedirs(a.out, exist_ok=True)
        syms_sorted = sorted(sym2id.keys())
        emb_sub = np.vstack([E_all[sym2id[s]] for s in syms_sorted]).astype(np.float32)
        np.savez_compressed(npz_cache, syms=np.array(syms_sorted, dtype=object),
                            token_ids=np.array([sym2id[s] for s in syms_sorted], dtype=np.int32),
                            emb=emb_sub, template=np.array(tpl_used))
        EMB = {s: emb_sub[i].astype(np.float64) for i, s in enumerate(syms_sorted)}
        del E_all; gc.collect()
        print(f"[table] cached {len(EMB):,} gene token vectors -> {npz_cache}", flush=True)

    P = pd.read_pickle(a.paralog)
    P["oid"] = P.header.astype(str).str.split("_").str[0].str.replace(r"\.0$", "", regex=True)
    d = d.copy()
    d["cluster"] = d["ORF_ID"].map(P.drop_duplicates("oid").set_index("oid")["cluster"])
    if "NCBI" in d.columns and P["header"].astype(str).str.contains("_").any():
        P["ncbi"] = P.header.astype(str).str.split("_").str[1].str.replace(r"\.0$", "", regex=True)
        d["cluster"] = d["cluster"].fillna(d["NCBI"].astype(str).str.replace(r"\.0$", "", regex=True).map(P.drop_duplicates("ncbi").set_index("ncbi")["cluster"]))
    d["cluster"] = d["cluster"].fillna(d[sym_col].astype(str).map(P.groupby("sym")["cluster"].first()))

    sil_ids = {l.strip().replace(".0", "") for l in open(a.silent) if l.strip()}
    rep_ids = {l.strip().replace(".0", "") for l in open(a.reporter) if l.strip()}

    has_cg = d[sym_col].astype(str).isin(EMB)
    print(f"[table] total BOGO ORFs with dedicated CellGemma token: {int(has_cg.sum()):,}/{len(d):,} ({100*has_cg.mean():.1f}%)", flush=True)
    print(f"[table] silent_1975 ORFs with dedicated CellGemma token: {int((d.ORF_ID.isin(sil_ids) & has_cg).sum()):,}/{len(sil_ids):,} "
          f"({100*(d.ORF_ID.isin(sil_ids) & has_cg).sum()/max(1,len(sil_ids)):.1f}%)", flush=True)

    M = d[has_cg & d["cluster"].notna() & d[CON].notna().all(axis=1)].copy()
    A = np.vstack([EMB[s] for s in M[sym_col].astype(str)]).astype(np.float64)
    A = np.nan_to_num(A[:, np.nanstd(A, 0) > 0])

    Xp10 = PCA(10, random_state=0).fit_transform(StandardScaler().fit_transform(A))
    r_pc1_len = float(np.corrcoef(Xp10[:, 0], M["loglen"].values)[0, 1])
    M10 = np.column_stack([np.ones(len(M)), Xp10])
    b10, *_ = np.linalg.lstsq(M10, M["loglen"].values, rcond=None)
    r2_len = float(1.0 - np.var(M["loglen"].values - M10 @ b10) / np.var(M["loglen"].values))
    print(f"[diag] CellGemma token PC1 vs loglen r = {r_pc1_len:+.3f} | loglen R2 from 10 PCs = {r2_len:.3f}", flush=True)

    rows = []
    for st_name, mask in [("full", np.ones(len(M), dtype=bool)),
                          ("reporter_7396", M["ORF_ID"].isin(rep_ids).values),
                          ("silent", M["ORF_ID"].isin(sil_ids).values)]:
        S, As = M[mask], A[mask]
        Xc, g = S[CON].values, S["cluster"].values.astype(int)
        print(f"\n--- (A) CellGemma Static Token Table | Stratum: {st_name} (n={len(S):,}) ---", flush=True)
        for drug in DRUGS:
            y = S["eff_" + drug].values.astype(float)
            ok = np.isfinite(y)
            con_v, both_v, d_pp, only_v, res_v = eval_stagewise_infold_pca(
                Xc[ok], As[ok], y[ok], g[ok], ceil_map[drug], npc=a.npc
            )
            rows.append(dict(representation="CellGemma E4B gene tokens", stratum=st_name, drug=drug,
                             n=int(ok.sum()), con=con_v, stage_both=both_v, delta_stage_pp=d_pp,
                             cg_only=only_v, repr_resid=res_v))
            print(f"  {st_name:<14} {drug:<12} n={int(ok.sum()):>5} | con {con_v:6.2f}%  both {both_v:6.2f}%  "
                  f"Δ {d_pp:+6.2f} pp | cg-only {only_v:6.2f}%  cg|resid {res_v:6.2f}%", flush=True)

    out = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, "cellgemma_stagewise.csv"), index=False)

    summ = out.groupby("stratum", sort=False)[["con", "stage_both", "delta_stage_pp", "cg_only", "repr_resid"]].mean().round(2)
    print("\n=== (A) CELLGEMMA STATIC GENE-TOKEN SUMMARY (PEARSON % OF CEILING) ===\n" + summ.to_string(), flush=True)

    prof_corrs = {}
    for st in out["stratum"].unique():
        q = out[out["stratum"] == st]
        r_raw = stats.pearsonr(q["con"].values, q["cg_only"].values)
        sp_raw = stats.spearmanr(q["con"].values, q["cg_only"].values)
        r_res = stats.pearsonr(q["con"].values, q["repr_resid"].values)
        w_res = stats.wilcoxon(q["repr_resid"].values, alternative="greater")
        prof_corrs[st] = {
            "cg_only_vs_construct_pearson_r": float(r_raw.statistic),
            "cg_only_vs_construct_pearson_p": float(r_raw.pvalue),
            "cg_only_vs_construct_spearman_rho": float(sp_raw.statistic),
            "cg_resid_vs_construct_pearson_r": float(r_res.statistic),
            "cg_resid_vs_construct_pearson_p": float(r_res.pvalue),
            "n_drugs_resid_gt_0": int((q["repr_resid"] > 0).sum()),
            "wilcoxon_resid_gt_0_p": float(w_res.pvalue),
        }
        print(f"  [{st:<13}] cg_only vs construct r = {r_raw.statistic:+.3f} (p={r_raw.pvalue:.4f}) | "
              f"cg_resid vs construct r = {r_res.statistic:+.3f} (p={r_res.pvalue:.4f}) | "
              f"resid>0: {int((q['repr_resid']>0).sum())}/8 (p={w_res.pvalue:.4f})", flush=True)

    json.dump({
        "template": tpl_used,
        "pc1_vs_loglen_r": r_pc1_len,
        "loglen_R2_from_10PCs": r2_len,
        "summary_means": json.loads(summ.to_json(orient="index")),
        "profile_correlations": prof_corrs,
    }, open(os.path.join(a.out, "cellgemma_table_summary.json"), "w"), indent=2)
    return out


def read_10x_mtx_sparse(mtx_dir):
    import scipy.io
    feat_f = os.path.join(mtx_dir, "features.tsv.gz")
    if not os.path.exists(feat_f):
        feat_f = os.path.join(mtx_dir, "genes.tsv.gz")
    feats = pd.read_csv(feat_f, sep="\t", header=None, dtype=str)
    g_syms = feats[1].values if feats.shape[1] >= 2 else feats[0].values
    mtx_f = os.path.join(mtx_dir, "matrix.mtx.gz")
    if not os.path.exists(mtx_f):
        mtx_f = os.path.join(mtx_dir, "matrix.mtx")
    X_csr = scipy.io.mmread(mtx_f).T.tocsr().astype(np.float32)
    return X_csr, g_syms


def topk_positive_genes_in_csr(X_csr, topk=1000):
    n_cells, n_genes = X_csr.shape
    cell_hits = np.zeros(n_genes, dtype=np.int64)
    indptr, indices, data = X_csr.indptr, X_csr.indices, X_csr.data
    for i in range(n_cells):
        s, e = indptr[i], indptr[i + 1]
        if e <= s:
            continue
        row_d = data[s:e]
        pos = row_d > 0
        if not np.any(pos):
            continue
        row_i = indices[s:e][pos]
        row_d = row_d[pos]
        if len(row_d) <= topk:
            cell_hits[row_i] += 1
        else:
            part = np.argpartition(-row_d, topk)[:topk]
            cell_hits[row_i[part]] += 1
    return cell_hits


def run_mode_context(a, d):
    amap = pd.read_pickle(a.alias) if (a.alias and os.path.exists(a.alias)) else {}
    sym_col = "Gene_Symbol" if "Gene_Symbol" in d.columns else "sym"
    for oid, sym in zip(d["ORF_ID"].values, d[sym_col].astype(str).values):
        amap.setdefault(sym.upper(), oid)

    sil_ids = {l.strip().replace(".0", "") for l in open(a.silent) if l.strip()}
    rep_ids = {l.strip().replace(".0", "") for l in open(a.reporter) if l.strip()}
    all_oids = set(d["ORF_ID"].values)

    cond_dirs = {}
    for cond in ("DMSO", "TFT", "DOX", "CDDP", "PTX"):
        p = os.path.join(a.sc_root, f"{cond}_v3", "outs", "filtered_feature_bc_matrix")
        if os.path.exists(p):
            cond_dirs[cond] = p
    if not cond_dirs:
        sys.exit(f"ERROR: No 10x matrices found under {a.sc_root}!")

    ever_by_cond, detected_any_by_cond = {}, {}
    orf_cell_hits_total = {oid: 0 for oid in all_oids}
    total_cells = 0

    print(f"\n--- (B) Empirical CellGemma `Source: top-{a.topk} (>0)` Context Entry Across HeLa scRNA-seq ---", flush=True)
    for cond, mdir in cond_dirs.items():
        X_csr, g_syms = read_10x_mtx_sparse(mdir)
        total_cells += X_csr.shape[0]
        hits_top = topk_positive_genes_in_csr(X_csr, topk=a.topk)
        hits_any = np.bincount(X_csr.indices[X_csr.data > 0], minlength=X_csr.shape[1])

        oids_ever_top, oids_ever_any = set(), set()
        for g_i, gs in enumerate(g_syms):
            oid = amap.get(str(gs).strip().upper())
            if oid and oid in all_oids:
                if hits_any[g_i] > 0:
                    oids_ever_any.add(oid)
                if hits_top[g_i] > 0:
                    oids_ever_top.add(oid)
                    orf_cell_hits_total[oid] += int(hits_top[g_i])

        ever_by_cond[cond] = oids_ever_top
        detected_any_by_cond[cond] = oids_ever_any
        print(f"  [{cond:<5}] cells={X_csr.shape[0]:,d} | all_14506 ever in top-{a.topk}: {len(oids_ever_top):,d} ({100*len(oids_ever_top)/len(all_oids):.1f}%) "
              f"[detected>=1 UMI: {len(oids_ever_any):,d}] | silent_1975 ever in top-{a.topk}: "
              f"{len(oids_ever_top & sil_ids):,d}/{len(sil_ids)} ({100*len(oids_ever_top & sil_ids)/len(sil_ids):.1f}%)", flush=True)

    union_top = set().union(*ever_by_cond.values())
    union_any = set().union(*detected_any_by_cond.values())
    dmso_top  = ever_by_cond.get("DMSO", set())
    ge5_top   = {oid for oid, c in orf_cell_hits_total.items() if c >= 5}

    res = {
        "total_cells_5_conditions": int(total_cells),
        "topk": int(a.topk),
        "DMSO_basal_only": {
            "all_14506_ever_in_topk": int(len(dmso_top)),
            "all_14506_pct_never_in_topk": round(100.0 * (len(all_oids) - len(dmso_top)) / len(all_oids), 2),
            "reporter_7396_ever_in_topk": int(len(dmso_top & rep_ids)),
            "reporter_7396_pct_never_in_topk": round(100.0 * (len(rep_ids) - len(dmso_top & rep_ids)) / len(rep_ids), 2),
            "silent_1975_ever_in_topk": int(len(dmso_top & sil_ids)),
            "silent_1975_pct_never_in_topk": round(100.0 * (len(sil_ids) - len(dmso_top & sil_ids)) / len(sil_ids), 2),
        },
        "Pooled_5_conditions_38139_cells": {
            "all_14506_detected_ge1_UMI": int(len(union_any)),
            "all_14506_ever_in_topk_ge1_cell": int(len(union_top)),
            "all_14506_pct_never_in_topk": round(100.0 * (len(all_oids) - len(union_top)) / len(all_oids), 2),
            "silent_1975_detected_ge1_UMI": int(len(union_any & sil_ids)),
            "silent_1975_ever_in_topk_ge1_cell": int(len(union_top & sil_ids)),
            "silent_1975_in_topk_ge5_cells": int(len(ge5_top & sil_ids)),
            "silent_1975_pct_never_in_topk_ge1_cell": round(100.0 * (len(sil_ids) - len(union_top & sil_ids)) / len(sil_ids), 2),
            "silent_1975_pct_excluded_at_ge5_cells": round(100.0 * (len(sil_ids) - len(ge5_top & sil_ids)) / len(sil_ids), 2),
        },
    }
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "cellgemma_context_entry.json"), "w"), indent=2)
    print("\n=== (B) CONTEXT ENTRY SUMMARY ===")
    print(json.dumps(res, indent=2), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both", choices=["table", "context", "both"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--bogo", default="./bogo.pkl")
    ap.add_argument("--paralog", default="./paralog_merged.pkl")
    ap.add_argument("--alias", default="./alias_map.pkl")
    ap.add_argument("--gene-info", default="./Homo_sapiens.gene_info.gz")
    ap.add_argument("--silent", default="./silent_ids.txt")
    ap.add_argument("--reporter", default="./reporter_active_ids.txt")
    ap.add_argument("--sc-root", default="./external_data/sc_temp")
    ap.add_argument("--topk", type=int, default=1000)
    ap.add_argument("--npc", type=int, default=64)
    ap.add_argument("--out", default="./cellgemma_out")
    a = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(a.bogo)) or ".")
    import prep
    from prep import ceil_of

    d = pd.read_pickle(a.bogo)
    d["ORF_ID"] = d["ORF_ID"].astype(str).str.replace(r"\.0$", "", regex=True)
    ceil_map = {k: float(ceil_of(d, k)) for k in DRUGS}

    if a.mode in ("context", "both"):
        run_mode_context(a, d)
    if a.mode in ("table", "both"):
        run_mode_table(a, d, ceil_map)


if __name__ == "__main__":
    main()
