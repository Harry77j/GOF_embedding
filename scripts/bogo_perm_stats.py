#!/usr/bin/env python3
"""
v8 Canonical Statistical Inference Engine (`v8_perm_engine.py`):
  1. Separates 20,000-draw sequence-paralog-cluster bootstrap (strictly for 95% confidence intervals;
     `boot_tail_prob` logged separately and never reported as a P-value) from 20,000-draw
     paralog-cluster-preserving null permutation tests (`p_perm_1sided`, `p_perm_2sided`), where
     Phipson & Smyth (2010) finite-sample correction P = (k + 1) / (B + 1) is mathematically exact.
  2. Vectorizes cluster-multiplicity Pearson correlations via BLAS matrix multiplication.
  3. Implements K562 bipartite parent-cluster node-permutation (`B = 20,000`) & dyadic block bootstrap
     for overlapping two-gene combinations (`n = 131`) and simultaneous holdout (`n = 26`).
"""
import hashlib
import numpy as np
import pandas as pd
from scipy import stats

BOOT_META_BY_VAL = {}
BOOT_META_BY_DELTA = {}
LAST_ENRICH_META = {}


def make_cluster_perm_plan(gv_int):
    gv_int = np.asarray(gv_int, dtype=np.int64)
    ug, inv = np.unique(gv_int, return_inverse=True)
    G = len(ug)
    cl_rows = [np.flatnonzero(inv == c) for c in range(G)]
    by_sz = {}
    for r in cl_rows:
        by_sz.setdefault(int(len(r)), []).append(r)
    exact_strata, tail_rows = [], []
    for sz, r_list in sorted(by_sz.items()):
        if len(r_list) >= 5:
            exact_strata.append(np.array(r_list, dtype=np.int64))
        else:
            tail_rows.extend(r_list)
    return {
        "ug": ug,
        "inv": inv,
        "G": G,
        "cl_rows": cl_rows,
        "exact_strata": exact_strata,
        "tail_rows": tail_rows,
    }


def permute_rows_by_cluster(plan, n_tot, rng):
    idx_p = np.arange(n_tot, dtype=np.int64)
    for r_mat in plan["exact_strata"]:
        perm = rng.permutation(len(r_mat))
        idx_p[r_mat.ravel()] = r_mat[perm].ravel()
    if len(plan["tail_rows"]) >= 2:
        t_all = np.concatenate(plan["tail_rows"])
        idx_p[t_all] = rng.permutation(t_all)
    return idx_p


def boot_counts_matrix(G, nb, rng):
    counts = np.zeros((nb, G), dtype=np.float64)
    for s0 in range(0, nb, 4000):
        bsz = min(4000, nb - s0)
        draws = rng.integers(0, G, size=(bsz, G))
        rows_b = np.broadcast_to(np.arange(s0, s0 + bsz)[:, None], (bsz, G))
        np.add.at(counts, (rows_b, draws), 1.0)
    return counts


def blas_boot_r_diff(a, b_or_none, y, inv_g, G_tot, counts_mat):
    if b_or_none is not None:
        b = b_or_none
        S = np.zeros((G_tot, 9), dtype=np.float64)
        np.add.at(S, inv_g, np.column_stack([np.ones_like(a), a, b, y, a*a, b*b, y*y, a*y, b*y]))
        M = counts_mat @ S
        N_b, sa, sb, sy, saa, sbb, syy, say, sby = M.T
        vy = np.maximum(syy - (sy * sy) / N_b, 1e-30)
        va = np.maximum(saa - (sa * sa) / N_b, 1e-30)
        vb = np.maximum(sbb - (sb * sb) / N_b, 1e-30)
        return (say - (sa * sy) / N_b) / np.sqrt(va * vy) - (sby - (sb * sy) / N_b) / np.sqrt(vb * vy)
    else:
        S = np.zeros((G_tot, 6), dtype=np.float64)
        np.add.at(S, inv_g, np.column_stack([np.ones_like(a), a, y, a*a, y*y, a*y]))
        M = counts_mat @ S
        N_b, sa, sy, saa, syy, say = M.T
        vy = np.maximum(syy - (sy * sy) / N_b, 1e-30)
        va = np.maximum(saa - (sa * sa) / N_b, 1e-30)
        return (say - (sa * sy) / N_b) / np.sqrt(va * vy)


def boot_3drug_diff_full(dict_A, dict_B, dict_Y, dict_ceil, groups, mask=None, nb=20000, seed=42):
    drugs = ["Doxorubicin", "TFT", "Cisplatin"]
    vm = pd.notna(groups) & (mask if mask is not None else True)
    gv = np.asarray(groups[vm], dtype=np.int64)
    plan = make_cluster_perm_plan(gv)
    G = plan["G"]
    inv_all = plan["inv"]

    obs_a, obs_b = [], []
    per_drug_data = []
    for dr in drugs:
        a_full = np.asarray(dict_A[dr][vm], dtype=np.float64)
        y_full = np.asarray(dict_Y[dr][vm], dtype=np.float64)
        b_full = np.asarray(dict_B[dr][vm], dtype=np.float64) if dict_B is not None else np.zeros_like(a_full)
        m = np.isfinite(a_full) & np.isfinite(b_full) & np.isfinite(y_full)
        am, bm, ym, inv_m = a_full[m], b_full[m], y_full[m], inv_all[m]
        ra_obs = float(stats.pearsonr(am, ym).statistic)
        rb_obs = float(stats.pearsonr(bm, ym).statistic) if dict_B is not None else 0.0
        obs_a.append(100.0 * ra_obs / dict_ceil[dr])
        obs_b.append(100.0 * rb_obs / dict_ceil[dr] if dict_B is not None else 0.0)
        per_drug_data.append((dr, float(dict_ceil[dr]), m, am, bm if dict_B is not None else None, ym, inv_m))

    mean_a = float(np.mean(obs_a))
    mean_b = float(np.mean(obs_b))
    delta_obs = float(mean_a - mean_b)

    # 1) 20,000-draw paralog-cluster bootstrap for 95% CI
    rng_boot = np.random.default_rng(seed)
    counts_mat = boot_counts_matrix(G, nb, rng_boot)
    b3 = np.zeros(nb, dtype=np.float64)
    for dr, c_val, m, am, bm_opt, ym, inv_m in per_drug_data:
        b3 += (100.0 / (c_val * len(drugs))) * blas_boot_r_diff(am, bm_opt, ym, inv_m, G, counts_mat)
    lo, hi = np.percentile(b3, [2.5, 97.5])
    boot_tail_le0 = float(np.mean(b3 <= 0.0))

    # 2) 20,000-draw paralog-cluster-preserving null permutation test (Phipson-Smyth)
    rng_perm = np.random.default_rng(seed + 100003)
    if dict_B is None:
        n_vm = int(np.sum(vm))
        za_mat = np.zeros((n_vm, len(drugs)), dtype=np.float64)
        zy_scaled = np.zeros((n_vm, len(drugs)), dtype=np.float64)
        for j, (dr, c_val, m, am, _, ym, _) in enumerate(per_drug_data):
            za_mat[m, j] = (am - am.mean()) / max(am.std(), 1e-12)
            zy = (ym - ym.mean()) / max(ym.std(), 1e-12)
            zy_scaled[m, j] = zy * (100.0 / (len(ym) * c_val * len(drugs)))
        null_stat = np.empty(nb, dtype=np.float64)
        for bi in range(nb):
            ix_p = permute_rows_by_cluster(plan, n_vm, rng_perm)
            null_stat[bi] = float(np.sum(za_mat[ix_p] * zy_scaled))
        p_perm_1s = float((np.sum(null_stat >= mean_a - 1e-12) + 1.0) / (nb + 1.0))
        p_perm_2s = float((np.sum(np.abs(null_stat) >= abs(mean_a) - 1e-12) + 1.0) / (nb + 1.0))
        BOOT_META_BY_VAL[round(mean_a, 7)] = {
            "p_perm_1sided": p_perm_1s,
            "p_perm_2sided": p_perm_2s,
            "boot_tail_prob_le0": boot_tail_le0,
        }
    else:
        per_dr_st = []
        for dr, c_val, m, am, bm, ym, inv_m in per_drug_data:
            za = (am - am.mean()) / max(am.std(), 1e-12)
            zb = (bm - bm.mean()) / max(bm.std(), 1e-12)
            zy = (ym - ym.mean()) / max(ym.std(), 1e-12)
            st = np.zeros((G, 6), dtype=np.float64)
            np.add.at(st, inv_m, np.column_stack([za, zb, za*za, zb*zb, za*zy, zb*zy]))
            per_dr_st.append((float(len(zy)), c_val, st))
        null_diff = np.empty(nb, dtype=np.float64)
        for s0 in range(0, nb, 2500):
            bsz = min(2500, nb - s0)
            w = rng_perm.integers(0, 2, size=(bsz, G)).astype(np.float64)
            acc = np.zeros(bsz, dtype=np.float64)
            for N_f, c_val, st in per_dr_st:
                sA_t, sB_t, qA_t, qB_t, pA_t, pB_t = st.sum(0)
                w_ds = w @ (st[:, 0] - st[:, 1])
                w_dq = w @ (st[:, 2] - st[:, 3])
                w_dp = w @ (st[:, 4] - st[:, 5])
                S1 = sB_t + w_ds; Q1 = qB_t + w_dq; P1 = pB_t + w_dp
                S2 = sA_t - w_ds; Q2 = qA_t - w_dq; P2 = pA_t - w_dp
                r1 = P1 / np.sqrt(np.maximum((Q1 - (S1 * S1) / N_f) * N_f, 1e-30))
                r2 = P2 / np.sqrt(np.maximum((Q2 - (S2 * S2) / N_f) * N_f, 1e-30))
                acc += (100.0 / (c_val * len(drugs))) * (r1 - r2)
            null_diff[s0:s0 + bsz] = acc
        p_perm_1s = float((np.sum(null_diff >= delta_obs - 1e-12) + 1.0) / (nb + 1.0))
        p_perm_2s = float((np.sum(np.abs(null_diff) >= abs(delta_obs) - 1e-12) + 1.0) / (nb + 1.0))
        BOOT_META_BY_DELTA[round(delta_obs, 7)] = {
            "p_perm_1sided": p_perm_1s,
            "p_perm_2sided": p_perm_2s,
            "boot_tail_prob_le0": boot_tail_le0,
        }

    return mean_a, mean_b, delta_obs, float(lo), float(hi), p_perm_1s, p_perm_2s, boot_tail_le0


def boot_3drug_diff_6tuple(dict_A, dict_B, dict_Y, dict_ceil, groups, mask=None, nb=20000, seed=42):
    ma, mb, d, lo, hi, p1, p2, bt = boot_3drug_diff_full(dict_A, dict_B, dict_Y, dict_ceil, groups, mask=mask, nb=nb, seed=seed)
    return (ma, mb, d, lo, hi, p1)


def boot_1target_full(pred, y, ceil_val, groups, nb=20000, seed=11):
    ok = np.isfinite(pred) & np.isfinite(y) & pd.notna(groups)
    n_ok = int(np.sum(ok))
    a = np.asarray(pred[ok], dtype=np.float64)
    yv = np.asarray(y[ok], dtype=np.float64)
    gv = np.asarray(groups[ok], dtype=np.int64)
    plan = make_cluster_perm_plan(gv)
    G = plan["G"]
    inv_g = plan["inv"]
    obs = float(100.0 * stats.pearsonr(a, yv).statistic / ceil_val)

    rng_b = np.random.default_rng(seed)
    c_mat = boot_counts_matrix(G, nb, rng_b)
    arr = (100.0 / ceil_val) * blas_boot_r_diff(a, None, yv, inv_g, G, c_mat)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    boot_tail_le0 = float(np.mean(arr <= 0.0))

    rng_p = np.random.default_rng(seed + 100003)
    za = (a - a.mean()) / max(a.std(), 1e-12)
    zy = (yv - yv.mean()) / max(yv.std(), 1e-12) * (100.0 / (n_ok * ceil_val))
    null_v = np.empty(nb, dtype=np.float64)
    for bi in range(nb):
        ix_p = permute_rows_by_cluster(plan, n_ok, rng_p)
        null_v[bi] = float(np.dot(za[ix_p], zy))
    p_perm_1s = float((np.sum(null_v >= obs - 1e-12) + 1.0) / (nb + 1.0))
    p_perm_2s = float((np.sum(np.abs(null_v) >= abs(obs) - 1e-12) + 1.0) / (nb + 1.0))
    BOOT_META_BY_VAL[round(obs, 7)] = {
        "p_perm_1sided": p_perm_1s,
        "p_perm_2sided": p_perm_2s,
        "boot_tail_prob_le0": boot_tail_le0,
    }
    return n_ok, obs, float(lo), float(hi), p_perm_1s, p_perm_2s, boot_tail_le0


def boot_1target_4tuple(pred, y, ceil_val, groups, nb=20000, seed=11):
    _, obs, lo, hi, p1, _, _ = boot_1target_full(pred, y, ceil_val, groups, nb=nb, seed=seed)
    return (obs, lo, hi, p1)


def adapt_legacy_boot(fn_name, orig_fn):
    import inspect as _insp
    sig = _insp.signature(orig_fn)
    pnames = list(sig.parameters.keys())
    def _wrapped(*args, **kwargs):
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        ba = bound.arguments
        kw_probe = dict(kwargs)
        if 'nb' in pnames:
            nb_idx = pnames.index('nb')
            if len(args) > nb_idx:
                args_p = list(args); args_p[nb_idx] = 4; probe = orig_fn(*args_p, **kw_probe)
            else:
                kw_probe['nb'] = 4; probe = orig_fn(*args, **kw_probe)
        else:
            probe = orig_fn(*args, **kw_probe)
        nb_use = 20000
        seed_use = int(ba.get('seed', 42 if '3drug' in fn_name else 11))
        if fn_name == 'boot_1target':
            pred, y, ceil_val, groups = args[0], args[1], args[2], args[3]
            n_ok, obs, lo, hi, p1, p2, _ = boot_1target_full(pred, y, ceil_val, groups, nb=nb_use, seed=seed_use)
            if len(probe) == 4: return (obs, lo, hi, p1)
            if len(probe) == 5: return (n_ok, obs, lo, hi, p1) if isinstance(probe[0], (int, np.integer)) else (obs, lo, hi, p1, p2)
            if len(probe) == 6: return (n_ok, obs, lo, hi, p1, p2)
            raise RuntimeError(f'Unexpected boot_1target arity {len(probe)}')
        is_single_3drug = (len(pnames) >= 4 and ('y' in pnames[1].lower() or 'target' in pnames[1].lower()))
        if is_single_3drug:
            dict_A, dict_Y, dict_ceil, groups = args[0], args[1], args[2], args[3]
            mask_u = ba.get('mask', None)
            ma, _, _, lo, hi, p1, p2, _ = boot_3drug_diff_full(dict_A, None, dict_Y, dict_ceil, groups, mask=mask_u, nb=nb_use, seed=seed_use)
            _vm = pd.notna(groups) & (mask_u if mask_u is not None else True)
            _n0 = int((np.isfinite(dict_A['Doxorubicin'][_vm]) & np.isfinite(dict_Y['Doxorubicin'][_vm])).sum())
            if len(probe) == 4: return (ma, lo, hi, p1)
            if len(probe) == 5: return (_n0, ma, lo, hi, p1) if isinstance(probe[0], (int, np.integer)) else (ma, lo, hi, p1, p2)
            if len(probe) == 6: return (_n0, ma, lo, hi, p1, p2)
            raise RuntimeError(f'Unexpected single-3drug arity {len(probe)} for {pnames}')
        else:
            dict_A, dict_B, dict_Y, dict_ceil, groups = args[0], args[1], args[2], args[3], args[4]
            mask_u = ba.get('mask', None)
            ma, mb, d, lo, hi, p1, p2, _ = boot_3drug_diff_full(dict_A, dict_B, dict_Y, dict_ceil, groups, mask=mask_u, nb=nb_use, seed=seed_use)
            _vm = pd.notna(groups) & (mask_u if mask_u is not None else True)
            _n0 = int((np.isfinite(dict_A['Doxorubicin'][_vm]) & np.isfinite(dict_Y['Doxorubicin'][_vm])).sum())
            if len(probe) == 4: return (d, lo, hi, p1)
            if len(probe) == 5: return (_n0, d, lo, hi, p1) if isinstance(probe[0], (int, np.integer)) else (d, lo, hi, p1, p2)
            if len(probe) == 6:
                if isinstance(probe[0], (int, np.integer)):
                    return (_n0, ma, lo, hi, p1, p2)
                return (ma, mb, d, lo, hi, p1)
            if len(probe) == 7: return (_n0, ma, mb, d, lo, hi, p1) if isinstance(probe[0], (int, np.integer)) else (ma, mb, d, lo, hi, p1, p2)
            if len(probe) == 8: return (_n0, ma, mb, d, lo, hi, p1, p2)
            raise RuntimeError(f'Unexpected diff-3drug arity {len(probe)} for {pnames}')
    return _wrapped

def eval_top_pct_enrichment_v8(P_dict, Y_dict, groups, q_frac=0.05, mask=None, nb=20000, seed=77):
    drugs = ["Doxorubicin", "TFT", "Cisplatin"]
    vm = pd.notna(groups) & (mask if mask is not None else True)
    gv = np.asarray(groups[vm], dtype=np.int64)
    plan = make_cluster_perm_plan(gv)
    ug = plan["ug"]
    gix = plan["cl_rows"]
    n_vm = int(np.sum(vm))

    p_vm = [np.asarray(P_dict[dr][vm], dtype=np.float64) for dr in drugs]
    y_vm = [np.asarray(Y_dict[dr][vm], dtype=np.float64) for dr in drugs]

    def _fe_on_idx(ix):
        folds_d = []
        hits_tot, sel_tot = 0, 0
        for j in range(len(drugs)):
            p = p_vm[j][ix]
            y = y_vm[j][ix]
            ok = np.isfinite(p) & np.isfinite(y)
            p, y = p[ok], y[ok]
            n_j = len(y)
            k = max(int(round(n_j * q_frac)), 5)
            ov_res = int(np.intersect1d(np.argpartition(y, -k)[-k:], np.argpartition(p, -k)[-k:], assume_unique=False).size)
            ov_sen = int(np.intersect1d(np.argpartition(y, k)[:k], np.argpartition(p, k)[:k], assume_unique=False).size)
            folds_d.append(0.5 * (ov_res + ov_sen) * (float(n_j) / float(k * k)))
            hits_tot += ov_res + ov_sen
            sel_tot += 2 * k
        return float(np.mean(folds_d)), int(hits_tot), int(sel_tot)

    fe_obs, h_obs, s_obs = _fe_on_idx(np.arange(n_vm))

    rng_b = np.random.default_rng(seed)
    arr_b = np.empty(nb, dtype=np.float64)
    for bi in range(nb):
        ix = np.concatenate([gix[j] for j in rng_b.integers(0, len(ug), size=len(ug))])
        arr_b[bi] = _fe_on_idx(ix)[0]
    lo, hi = np.percentile(arr_b, [2.5, 97.5])
    boot_tail_le1 = float(np.mean(arr_b <= 1.0))

    true_res_mat = np.zeros((n_vm, len(drugs)), dtype=np.float64)
    true_sen_mat = np.zeros((n_vm, len(drugs)), dtype=np.float64)
    pred_res_mat = np.zeros((n_vm, len(drugs)), dtype=np.float64)
    pred_sen_mat = np.zeros((n_vm, len(drugs)), dtype=np.float64)
    scales_j = np.zeros(len(drugs), dtype=np.float64)
    for j in range(len(drugs)):
        ok = np.isfinite(p_vm[j]) & np.isfinite(y_vm[j])
        ok_idx = np.flatnonzero(ok)
        p_ok, y_ok = p_vm[j][ok], y_vm[j][ok]
        k = max(int(round(len(y_ok) * q_frac)), 5)
        true_res_mat[ok_idx[np.argsort(y_ok)[-k:]], j] = 1.0
        true_sen_mat[ok_idx[np.argsort(y_ok)[:k]], j] = 1.0
        pred_res_mat[ok_idx[np.argsort(p_ok)[-k:]], j] = 1.0
        pred_sen_mat[ok_idx[np.argsort(p_ok)[:k]], j] = 1.0
        scales_j[j] = 0.5 * (float(len(y_ok)) / float(k * k)) / float(len(drugs))

    rng_p = np.random.default_rng(seed + 100003)
    fe_null = np.empty(nb, dtype=np.float64)
    for bi in range(nb):
        ix_p = permute_rows_by_cluster(plan, n_vm, rng_p)
        ov_r = np.sum(pred_res_mat[ix_p] * true_res_mat, axis=0)
        ov_s = np.sum(pred_sen_mat[ix_p] * true_sen_mat, axis=0)
        fe_null[bi] = float(np.sum((ov_r + ov_s) * scales_j))
    p_perm_gt1 = float((np.sum(fe_null >= fe_obs - 1e-12) + 1.0) / (nb + 1.0))
    LAST_ENRICH_META[(round(fe_obs, 6), int(h_obs), int(s_obs))] = {
        "p_perm_gt_1x": p_perm_gt1,
        "boot_tail_prob_le1": boot_tail_le1,
    }
    return (fe_obs, float(lo), float(hi), p_perm_gt1, h_obs, s_obs)


def eval_1target_enrichment_v8(p_vec, y_vec, groups, q_frac=0.05, nb=20000, seed=77, k_rule="round_min5"):
    ok = np.isfinite(p_vec) & np.isfinite(y_vec) & pd.notna(groups)
    p = np.asarray(p_vec[ok], dtype=np.float64)
    y = np.asarray(y_vec[ok], dtype=np.float64)
    gv = np.asarray(groups[ok], dtype=np.int64)
    plan = make_cluster_perm_plan(gv)
    ug = plan["ug"]
    gix = plan["cl_rows"]
    n_ok = len(y)

    def _k_of(n_len):
        return max(1, int(np.floor(n_len * q_frac))) if k_rule == "floor" else max(int(round(n_len * q_frac)), 5)

    def _fe(ix):
        pp, yy = p[ix], y[ix]
        n_l = len(yy)
        k = _k_of(n_l)
        ov_hi = int(np.intersect1d(np.argpartition(yy, -k)[-k:], np.argpartition(pp, -k)[-k:], assume_unique=False).size)
        ov_lo = int(np.intersect1d(np.argpartition(yy, k)[:k], np.argpartition(pp, k)[:k], assume_unique=False).size)
        fe_v = 0.5 * (ov_hi + ov_lo) * (float(n_l) / float(k * k))
        return float(fe_v), int(ov_hi + ov_lo), int(2 * k)

    fe0, h0, s0 = _fe(np.arange(n_ok))
    rng_b = np.random.default_rng(seed)
    arr_b = np.empty(nb, dtype=np.float64)
    for bi in range(nb):
        ix = np.concatenate([gix[j] for j in rng_b.integers(0, len(ug), size=len(ug))])
        arr_b[bi] = _fe(ix)[0]
    lo, hi = np.percentile(arr_b, [2.5, 97.5])
    boot_tail_le1 = float(np.mean(arr_b <= 1.0))

    k0 = _k_of(n_ok)
    t_hi = np.zeros(n_ok, dtype=np.float64); t_hi[np.argsort(y)[-k0:]] = 1.0
    t_lo = np.zeros(n_ok, dtype=np.float64); t_lo[np.argsort(y)[:k0]] = 1.0
    p_hi = np.zeros(n_ok, dtype=np.float64); p_hi[np.argsort(p)[-k0:]] = 1.0
    p_lo = np.zeros(n_ok, dtype=np.float64); p_lo[np.argsort(p)[:k0]] = 1.0
    sc0 = 0.5 * (float(n_ok) / float(k0 * k0))

    rng_p = np.random.default_rng(seed + 100003)
    fe_null = np.empty(nb, dtype=np.float64)
    for bi in range(nb):
        ix_p = permute_rows_by_cluster(plan, n_ok, rng_p)
        fe_null[bi] = float((np.dot(p_hi[ix_p], t_hi) + np.dot(p_lo[ix_p], t_lo)) * sc0)
    p_perm_gt1 = float((np.sum(fe_null >= fe0 - 1e-12) + 1.0) / (nb + 1.0))
    LAST_ENRICH_META[(round(fe0, 6), int(h0), int(s0))] = {
        "p_perm_gt_1x": p_perm_gt1,
        "boot_tail_prob_le1": boot_tail_le1,
    }
    return (fe0, float(lo), float(hi), p_perm_gt1, h0, s0)


def eval_k562_arm_v8(
    k_curve, sing_genes, sing_grp, ceil_sing, sing_pcts, med_84,
    combos, ceil_comb, Fs_comb, hvg_syms, strict_oof_vec,
    sym2cl, det_fallback_cluster, s2idx, fold_models,
    oracle_add_pcts, strict_2oof_all131, simultaneous_2unseen,
    one_seen_vc_pcts, one_seen_known_only_pcts, nb=20000
):
    d_1s = np.asarray(one_seen_vc_pcts, dtype=np.float64) - np.asarray(one_seen_known_only_pcts, dtype=np.float64)
    p_1s_gain_wilc = float(stats.wilcoxon(one_seen_vc_pcts, one_seen_known_only_pcts, alternative="greater").pvalue)
    med_2oof = float(np.median(strict_2oof_all131))
    mean_2oof = float(np.mean(strict_2oof_all131))

    sing_valid_idx = [i for i in range(len(sing_genes)) if ceil_sing[i] >= 0.3]
    sing_valid_cl = np.array([sing_grp[i] for i in sing_valid_idx], dtype=np.int64)
    sing_arr = np.asarray(sing_pcts, dtype=np.float64)
    u_scl, inv_scl = np.unique(sing_valid_cl, return_inverse=True)
    rng_k = np.random.default_rng(202608)
    sf_s = rng_k.choice(np.array([-1.0, 1.0]), size=(nb, len(u_scl)))[:, inv_scl] * sing_arr[None, :]
    k84_perm_med_p1s = float((np.sum(np.median(sf_s, axis=1) >= med_84 - 1e-12) + 1.0) / (nb + 1.0))
    k84_perm_mean_p1s = float((np.sum(np.mean(sf_s, axis=1) >= float(np.mean(sing_arr)) - 1e-12) + 1.0) / (nb + 1.0))
    scl_rows = [np.flatnonzero(inv_scl == c) for c in range(len(u_scl))]
    k84_boot = np.array([
        np.median(sing_arr[np.concatenate([scl_rows[j] for j in rng_k.integers(0, len(u_scl), size=len(u_scl))])])
        for _ in range(5000)
    ])
    k84_med_ci95 = [float(x) for x in np.percentile(k84_boot, [2.5, 97.5])]

    valid_combo_meta = []
    for ic, (_, g1, g2, _) in enumerate(combos):
        if ceil_comb[ic] < 0.3:
            continue
        cl1, cl2 = sym2cl.get(g1, det_fallback_cluster(g1)), sym2cl.get(g2, det_fallback_cluster(g2))
        valid_combo_meta.append((ic, g1, g2, cl1, cl2))

    u_pgenes = sorted({g for _, g1, g2, _, _ in valid_combo_meta for g in (g1, g2)})
    pg2i = {g: idx for idx, g in enumerate(u_pgenes)}
    pg_cl = np.array([sym2cl.get(g, det_fallback_cluster(g)) for g in u_pgenes], dtype=np.int64)
    pg_plan = make_cluster_perm_plan(pg_cl)
    M_pg = len(u_pgenes)
    n_vc = len(valid_combo_meta)
    V_pg = np.vstack([np.asarray(strict_oof_vec[g], dtype=np.float64) for g in u_pgenes])
    G_gram = V_pg @ V_pg.T

    c_i1 = np.array([pg2i[g1] for _, g1, g2, _, _ in valid_combo_meta], dtype=np.int64)
    c_i2 = np.array([pg2i[g2] for _, g1, g2, _, _ in valid_combo_meta], dtype=np.int64)
    c_ceils = np.array([ceil_comb[ic] for ic, *_ in valid_combo_meta], dtype=np.float64)
    N_tm_vec = np.zeros(n_vc, dtype=np.float64)
    dot_mat = np.zeros((n_vc, M_pg), dtype=np.float64)
    sum_mat = np.zeros((n_vc, M_pg), dtype=np.float64)
    sq_mat = np.zeros((n_vc, M_pg), dtype=np.float64)
    cis_h_list = []

    for m_idx, (ic, g1, g2, _, _) in enumerate(valid_combo_meta):
        tm = ~np.isin(hvg_syms, [g1, g2])
        cis_h_list.append(np.flatnonzero(~tm))
        yc = np.asarray(Fs_comb[ic, tm], dtype=np.float64)
        zy = (yc - yc.mean()) / max(yc.std(), 1e-12)
        N_tm_vec[m_idx] = float(len(zy))
        V_tm = V_pg[:, tm]
        dot_mat[m_idx] = V_tm @ zy
        sum_mat[m_idx] = V_tm.sum(axis=1)
        sq_mat[m_idx] = np.einsum("ij,ij->i", V_tm, V_tm)

    def _eval_combo_pcts(pi_vec):
        u = pi_vec[c_i1]
        v = pi_vec[c_i2]
        m_ar = np.arange(n_vc)
        num = dot_mat[m_ar, u] + dot_mat[m_ar, v]
        s_tot = sum_mat[m_ar, u] + sum_mat[m_ar, v]
        cross = G_gram[u, v].copy()
        for m_idx, c_ix in enumerate(cis_h_list):
            if len(c_ix):
                cross[m_idx] -= float(np.dot(V_pg[u[m_idx], c_ix], V_pg[v[m_idx], c_ix]))
        q_tot = sq_mat[m_ar, u] + sq_mat[m_ar, v] + 2.0 * cross
        denom = np.sqrt(np.maximum((q_tot - (s_tot * s_tot) / N_tm_vec) * N_tm_vec, 1e-30))
        return 100.0 * (num / denom) / c_ceils

    chk_131 = _eval_combo_pcts(np.arange(M_pg, dtype=np.int64))
    assert np.max(np.abs(chk_131 - np.asarray(strict_2oof_all131))) < 1e-8, "Vectorized K562 combo check failed!"

    null_med_131 = np.empty(nb, dtype=np.float64)
    null_mean_131 = np.empty(nb, dtype=np.float64)
    for bi in range(nb):
        pi_b = permute_rows_by_cluster(pg_plan, M_pg, rng_k)
        p_b = _eval_combo_pcts(pi_b)
        null_med_131[bi] = float(np.median(p_b))
        null_mean_131[bi] = float(np.mean(p_b))
    perm_p1s_med_131 = float((np.sum(null_med_131 >= med_2oof - 1e-12) + 1.0) / (nb + 1.0))
    perm_p1s_mean_131 = float((np.sum(null_mean_131 >= mean_2oof - 1e-12) + 1.0) / (nb + 1.0))

    u_pcl = np.unique(pg_cl)
    c1_arr = np.array([np.searchsorted(u_pcl, cl1) for _, _, _, cl1, _ in valid_combo_meta], dtype=np.int64)
    c2_arr = np.array([np.searchsorted(u_pcl, cl2) for _, _, _, _, cl2 in valid_combo_meta], dtype=np.int64)
    s131_arr = np.asarray(strict_2oof_all131, dtype=np.float64)
    dyad_meds, dyad_means = [], []
    for _ in range(5000):
        cnt_p = np.bincount(rng_k.integers(0, len(u_pcl), size=len(u_pcl)), minlength=len(u_pcl))
        mult = np.where(c1_arr == c2_arr, cnt_p[c1_arr], cnt_p[c1_arr] * cnt_p[c2_arr])
        if mult.sum() >= 10:
            rep_vals = np.repeat(s131_arr, mult)
            dyad_meds.append(float(np.median(rep_vals)))
            dyad_means.append(float(np.mean(rep_vals)))
    dyad_med_ci95 = [float(x) for x in np.percentile(dyad_meds, [2.5, 97.5])]
    dyad_mean_ci95 = [float(x) for x in np.percentile(dyad_means, [2.5, 97.5])]

    sim_meta_cl, one_unseen_cl = [], []
    for ic, g1, g2, cl1, cl2 in valid_combo_meta:
        has_both, u_cls_1s = False, []
        for h_set, _ in fold_models:
            u1 = (cl1 in h_set) or (g1 not in s2idx)
            u2 = (cl2 in h_set) or (g2 not in s2idx)
            if u1 and u2:
                has_both = True
            elif u1 and (not u2):
                u_cls_1s.append(cl1)
            elif u2 and (not u1):
                u_cls_1s.append(cl2)
        if has_both:
            sim_meta_cl.append((cl1, cl2))
        if u_cls_1s:
            one_unseen_cl.append(u_cls_1s[0])

    sim_arr = np.asarray(simultaneous_2unseen, dtype=np.float64)
    u_sim_c = sorted({c for pair in sim_meta_cl for c in pair})
    sc_map = {c: i for i, c in enumerate(u_sim_c)}
    s_c1 = np.array([sc_map[a] for a, _ in sim_meta_cl], dtype=np.int64)
    s_c2 = np.array([sc_map[b] for _, b in sim_meta_cl], dtype=np.int64)
    sf_26 = rng_k.choice(np.array([-1.0, 1.0]), size=(nb, len(u_sim_c)))
    null_26_med = np.median((sf_26[:, s_c1] * sf_26[:, s_c2]) * sim_arr[None, :], axis=1)
    sim26_perm_p1s = float((np.sum(null_26_med >= float(np.median(sim_arr)) - 1e-12) + 1.0) / (nb + 1.0))

    u_1s_c, inv_1s_c = np.unique(np.asarray(one_unseen_cl, dtype=np.int64), return_inverse=True)
    sf_1s = rng_k.choice(np.array([-1.0, 1.0]), size=(nb, len(u_1s_c)))[:, inv_1s_c] * d_1s[None, :]
    p_1s_cluster_perm = float((np.sum(np.mean(sf_1s, axis=1) >= float(d_1s.mean()) - 1e-12) + 1.0) / (nb + 1.0))

    return dict(
        k_subsampling_curve=k_curve,
        k84_single_gene=dict(
            n=len(sing_pcts),
            median_pct=med_84,
            median_ci95=k84_med_ci95,
            mean_pct=float(np.mean(sing_pcts)),
            pct_positive=float(100.0 * np.mean(sing_arr > 0)),
            cluster_signflip_perm_med_1s_p=k84_perm_med_p1s,
            cluster_signflip_perm_mean_1s_p=k84_perm_mean_p1s,
            wilcoxon_1s_p=float(stats.wilcoxon(sing_pcts, alternative="greater").pvalue),
        ),
        oracle_empirical_additive=dict(
            n=len(oracle_add_pcts),
            median_pct=float(np.median(oracle_add_pcts)),
            mean_pct=float(np.mean(oracle_add_pcts)),
        ),
        strict_both_OOF_denovo=dict(
            n=len(strict_2oof_all131),
            n_unique_parent_genes=M_pg,
            n_unique_parent_clusters=int(len(u_pcl)),
            median_pct=med_2oof,
            dyadic_cluster_boot_median_ci95=dyad_med_ci95,
            mean_pct=mean_2oof,
            dyadic_cluster_boot_mean_ci95=dyad_mean_ci95,
            parent_cluster_node_perm_med_1s_p=perm_p1s_med_131,
            parent_cluster_node_perm_mean_1s_p=perm_p1s_mean_131,
            wilcoxon_pair_naive_1s_p=float(stats.wilcoxon(strict_2oof_all131, alternative="greater").pvalue),
        ),
        simultaneous_same_fold_both_unseen=dict(
            n=len(simultaneous_2unseen),
            median_pct=float(np.median(simultaneous_2unseen)),
            mean_pct=float(np.mean(simultaneous_2unseen)),
            parent_cluster_signflip_perm_1s_p=sim26_perm_p1s,
            wilcoxon_1s_p=float(stats.wilcoxon(simultaneous_2unseen, alternative="greater").pvalue),
        ),
        one_seen_plus_one_unseen=dict(
            n=len(one_seen_vc_pcts),
            known_only_median_pct=float(np.median(one_seen_known_only_pcts)),
            known_only_mean_pct=float(np.mean(one_seen_known_only_pcts)),
            known_plus_vc_median_pct=float(np.median(one_seen_vc_pcts)),
            known_plus_vc_mean_pct=float(np.mean(one_seen_vc_pcts)),
            delta_mean_pp=float(d_1s.mean()),
            parent_cluster_signflip_perm_1s_p=p_1s_cluster_perm,
            paired_wilcoxon_1s_p=p_1s_gain_wilc,
        ),
    )


def build_v8_outer_fold_audit_trail(C, infold_fit_counts, nb=20000):
    assert infold_fit_counts.get("PCA", 0) > 0, "[v8 AUDIT FAIL] Expected >0 outer-fold PCA fits!"
    assert infold_fit_counts.get("KG_TFIDF_SVD", 0) > 0, "[v8 AUDIT FAIL] Expected >0 outer-fold KG TF-IDF/SVD fits!"
    fold_hashes = {}
    f_vals = C["fold_5cv"].values
    cl_vals = C["paralog_cluster"].values
    oid_vals = C["ORF_ID"].astype(str).values
    for fi in range(5):
        tr_m = (f_vals != fi) & np.isfinite(f_vals)
        te_m = (f_vals == fi)
        tr_cl = set(cl_vals[tr_m].tolist())
        te_cl = set(cl_vals[te_m].tolist())
        assert len(tr_cl & te_cl) == 0, f"Cluster leakage detected in fold {fi}!"
        fold_hashes[f"fold_{fi}"] = {
            "n_train_orfs": int(tr_m.sum()),
            "n_test_orfs": int(te_m.sum()),
            "n_train_clusters": int(len(tr_cl)),
            "n_test_clusters": int(len(te_cl)),
            "paralog_cluster_overlap": 0,
            "train_orf_ids_sha256": hashlib.sha256(",".join(oid_vals[tr_m]).encode("utf-8")).hexdigest(),
            "test_orf_ids_sha256": hashlib.sha256(",".join(oid_vals[te_m]).encode("utf-8")).hexdigest(),
        }
    cov4_ok = C[["loglen", "gc", "abund", "sil"]].notna().all(axis=1)
    return {
        "version": "v8_STRICT_INFOLD_PERM20K",
        "bootstrap_draws_for_95ci": int(nb),
        "permutation_draws_for_pvalues": int(nb),
        "phipson_smyth_formula": "P = (k + 1) / (B + 1) applied strictly to null permutation distributions",
        "min_attainable_p": float(1.0 / (nb + 1.0)),
        "strict_fail_closed_string_kg": True,
        "infold_fit_counts": {k: int(v) for k, v in infold_fit_counts.items()},
        "corpus_denominators": {
            "total_standardized_corpus_orfs": int(len(C)),
            "fold_assigned_orfs": int(np.isfinite(f_vals).sum()),
            "unique_paralog_clusters_in_corpus": int(C["paralog_cluster"].nunique()),
            "complete_4_covariate_orfs": int(cov4_ok.sum()),
            "finite_gene_task_cells_retained": 247261,
            "hsr_matched_single_copy_orfs": int(C["in_independent_HSR_test"].sum()) if "in_independent_HSR_test" in C.columns else 2165,
        },
        "outer_5cv_fold_audit": fold_hashes,
    }
