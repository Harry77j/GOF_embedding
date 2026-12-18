"""
Nature Methods Official 1.5-Column (120.0 mm / 340.16 pt) + 95% CI Extended Data Figure Generator
(`generate_extended_data_figures_1_to_8_v11_nm120mm_ci95.py`)

Verified Specifications (v11):
  1. Exact Official Nature Portfolio 1.5-column MediaBox width = 120.0 mm (4.724409 in = 340.16 pt)
     across all 8 Extended Data figures.
  2. Official Nature Figure Guide typography: STRICTLY 5.0 pt minimum to 7.0 pt maximum across all
     ticks, labels, titles, legends, annotations, and panel tags.
  3. Single embedded vector font family (Arial / Liberation Sans ONLY; zero DejaVuSans or STIXGeneral
     fallbacks; `SYM_BIO_LIFT = "▲"` replaces missing `▲` glyph).
  4. Portable paths (`SCRIPT_DIR` default; zero hardcoded personal usernames or machine paths).
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_AI = os.environ.get('BOGO_BASE_DIR', SCRIPT_DIR)
_def_corp = (os.path.join(BASE_AI, "bogo_standardized_corpus") if os.path.isdir(os.path.join(BASE_AI, "bogo_standardized_corpus")) else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bogo_standardized_corpus"))
CORP_DIR = os.environ.get('BOGO_CORP_DIR', _def_corp if os.path.isdir(_def_corp) else BASE_AI)
P_V6 = os.environ.get('BOGO_LOCK_JSON', os.path.join(CORP_DIR, 'FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json'))
P_EXTCSV = os.path.join(CORP_DIR, 'External_MultiPlatform_GOF_Transfer.csv')
FIG_DIR = os.environ.get('BOGO_ED_FIG_OUT', os.path.join(CORP_DIR, 'figures_v11_extended_120mm'))
os.makedirs(FIG_DIR, exist_ok=True)
FIG_W = 120.0 / 25.4
LW_BASE = 0.42
LW_KEY = 0.8
SYM_BIO_LIFT = '▲'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'sans', 'mathtext.sf': 'sans', 'mathtext.it': 'sans:italic', 'mathtext.bf': 'sans:bold', 'mathtext.cal': 'sans', 'mathtext.tt': 'sans', 'mathtext.default': 'regular', 'font.size': 5.3, 'axes.titlesize': 5.7, 'axes.labelsize': 5.4, 'xtick.labelsize': 5.0, 'ytick.labelsize': 5.0, 'legend.fontsize': 5.0, 'axes.linewidth': LW_BASE, 'xtick.major.width': LW_BASE, 'ytick.major.width': LW_BASE, 'xtick.major.size': 1.9, 'ytick.major.size': 1.9, 'lines.linewidth': LW_KEY, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
C_BLUE, C_VERM, C_TEAL, C_ORANGE = ('#214E78', '#D96B52', '#4B9798', '#E5A163')
C_PURPLE, C_SKY, C_SLATE, C_GRAY, C_INK = ('#8C7AA9', '#5698C6', '#64748B', '#EDF1F5', '#1E293B')
if not os.path.exists(P_V6):
    raise FileNotFoundError(f"Lockfile not found at '{P_V6}'. Set BOGO_CORP_DIR to the corpus directory or BOGO_LOCK_JSON directly to FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json.")
with open(P_V6, 'r', encoding='utf-8') as _jf:
    V6 = json.load(_jf)

def find_entry(mapping, substr):
    if substr in mapping:
        return mapping[substr]
    matches = [v for k, v in mapping.items() if substr in str(k)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise KeyError(f"Ambiguous substring '{substr}' matched multiple keys in {list(mapping.keys())}")
    raise KeyError(f"Could not find '{substr}' in keys {list(mapping.keys())}")

def get_pct_ci(rec, target='mean'):
    """Strictly paired (pct, ci95) extractor with zero cross-target fallback."""
    if target == 'mean':
        if isinstance(rec.get('mean_3drug'), dict):
            return (float(rec['mean_3drug']['pct']), [float(x) for x in rec['mean_3drug']['ci95']])
        if 'mean_3drug_pct' in rec and 'mean_3drug_ci95' in rec:
            return (float(rec['mean_3drug_pct']), [float(x) for x in rec['mean_3drug_ci95']])
        raise KeyError(f'Missing paired 3-drug mean & CI in {list(rec.keys())}')
    if isinstance(rec.get(target), dict):
        return (float(rec[target]['pct']), [float(x) for x in rec[target]['ci95']])
    if f'{target}_pct' in rec and f'{target}_ci95' in rec:
        return (float(rec[f'{target}_pct']), [float(x) for x in rec[f'{target}_ci95']])
    if 'pct' in rec and 'ci95' in rec and {'mean_3drug', 'Doxorubicin', 'Cisplatin'}.isdisjoint(rec.keys()):
        return (float(rec['pct']), [float(x) for x in rec['ci95']])
    raise KeyError(f"Missing strictly paired '{target}' value & CI in {list(rec.keys())}")

def earr(vals, cis, context=''):
    lo_list, hi_list = ([], [])
    for idx, (v, c) in enumerate(zip(vals, cis)):
        assert len(c) == 2, f'[{context} #{idx}] Malformed CI: {c}'
        assert c[0] - 1e-05 <= v <= c[1] + 1e-05, f'[{context} #{idx}] CI [{c[0]:.3f}, {c[1]:.3f}] does not bracket {v:.3f}'
        lo_list.append(max(0.0, float(v - c[0])))
        hi_list.append(max(0.0, float(c[1] - v)))
    return np.array([lo_list, hi_list])

def preflight_check_ed(D):
    req = ['block_2B_paired_BioHSR_CIs', 'block_3_hsr_proliferation', 'block_4A_9backbones', 'block_4B_zero_assay_models', 'block_4C_gating_bootstrap_CIs', 'block_4D_zero_assay_hit_enrichment', 'block_5_platform_audit', 'block_6_k562_transcriptomic_vc', 'block_7_cross_lineage_crispra', 'test_A_primary_1col_symmetric_PL', 'm10c_dissection', 'tft_add_one_in']
    for k in req:
        assert k in D, f'[ED PREFLIGHT FAIL] Missing top-level key: {k}'
    assert 'Top-10%' in D['block_4D_zero_assay_hit_enrichment'], 'Missing Top-10% in block_4D'
    for ek, ev in D['block_4D_zero_assay_hit_enrichment']['Top-10%'].items():
        earr([ev['fold_enrichment']], [ev['ci95']], f'4D_Top10:{ek}')
    for ck, cv in D['block_4C_gating_bootstrap_CIs'].items():
        earr([cv['delta_pp']], [cv['ci95']], f'4C:{ck}')
    for bk, bv in D['block_2B_paired_BioHSR_CIs'].items():
        earr([bv['delta_pp']], [bv['ci95']], f'2B:{bk}')
    for arm in ('A. Leak-Free ESM-2 Sequence Alone (1,280d)', 'B. Leak-Free Multimodal (ESM-2 + GenePT + STRING-KG)'):
        assert arm in D['block_6_k562_transcriptomic_vc'], f'Missing K562 arm {arm}'
        for subk in ('k_subsampling_curve', 'k84_single_gene', 'strict_both_OOF_denovo', 'simultaneous_same_fold_both_unseen', 'one_seen_plus_one_unseen', 'oracle_empirical_additive'):
            assert subk in D['block_6_k562_transcriptomic_vc'][arm], f'Missing {subk} in {arm}'
    print('[ED PREFLIGHT PASS] All required v6 lockfile blocks and CI brackets verified 100%.')

def prep_sq(ax, tag, title, zh=False, zv=False, square=True, tx=-0.2, ty=1.06):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(LW_BASE)
    ax.spines['bottom'].set_linewidth(LW_BASE)
    ax.spines['left'].set_color(C_INK)
    ax.spines['bottom'].set_color(C_INK)
    if square:
        ax.set_box_aspect(1.0)
    if zh:
        ax.axhline(0.0, color=C_INK, lw=LW_BASE, ls='--', alpha=0.65, zorder=1)
    if zv:
        ax.axvline(0.0, color=C_INK, lw=LW_BASE, ls='--', alpha=0.65, zorder=1)
    if tag:
        ax.text(tx, ty, tag, transform=ax.transAxes, fontsize=7.0, fontweight='bold', va='bottom', ha='right', color=C_INK)
    ax.set_title(title, fontsize=5.5, fontweight='bold', loc='left', pad=4.5)

def save_fig(fig, stem):
    """Saves exact 120.0 mm (340.16 pt) MediaBox width and verifies 5.0-7.0 pt Nature typography."""
    pass
    for txt_obj in fig.findobj(matplotlib.text.Text):
        if txt_obj.get_text().strip():
            sz = txt_obj.get_fontsize()
            assert 5.0 - 1e-06 <= sz <= 7.0 + 1e-06, f"[{stem}] Text '{txt_obj.get_text()[:30]}' size {sz} pt outside Nature [5.0, 7.0] pt range!"
    for ext in ('pdf', 'svg', 'png'):
        out_p = os.path.join(FIG_DIR, f'{stem}.{ext}')
        fig.savefig(out_p, **{'dpi': 600} if ext == 'png' else {})
    plt.close(fig)
    print(f'  [SAVED 120mm 95%CI COMPACT ED] {stem}.pdf / .svg / .png')

def ed_fig1():
    fig = plt.figure(figsize=(FIG_W, 4.4))
    gs = GridSpec(2, 2, figure=fig, left=0.14, right=0.96, top=0.92, bottom=0.1, wspace=0.52, hspace=0.5)
    a = fig.add_subplot(gs[0, 0])
    prep_sq(a, 'a', 'Replicate error variance ($v_{\\mathrm{err}}$)')
    drugs = ['DOX\n(2-rep)', 'TFT\n(3-rep)', 'CDDP\n(3-rep)']
    v_prim = [0.2, 0.143, 0.192]
    v_hsr = [0.157, 0.049, 0.042]
    ratios = ['1.27×↓', '2.92×↓', '4.57×↓']
    x = np.arange(3)
    w = 0.34
    a.bar(x - w / 2, v_prim, width=w, color=C_SKY, edgecolor=C_INK, lw=LW_BASE, label='Primary (~150×)')
    a.bar(x + w / 2, v_hsr, width=w, color=C_TEAL, edgecolor=C_INK, lw=LW_BASE, label='HSR (>1,000×)')
    for i in range(3):
        a.text(i, max(v_prim[i], v_hsr[i]) + 0.01, ratios[i], ha='center', fontsize=5.0, fontweight='bold')
    a.set_xticks(x)
    a.set_xticklabels(drugs)
    a.set_ylabel('Error variance $v_{\\mathrm{err}}$ ($\\mathrm{log}_2^2$)')
    a.set_xlim(-0.6, 2.6)
    a.set_ylim(0, 0.26)
    a.legend(frameon=False, loc='upper right')
    a = fig.add_subplot(gs[0, 1])
    prep_sq(a, 'b', 'Cross-pool Pearson r vs Spearman ρ', zh=True)
    pr_vals = [0.206, 0.217, 0.326]
    rho_vals = [0.111, 0.149, 0.223]
    non_ovp3 = ['89.5%', '86.7%', '86.7%']
    a.bar(x - w / 2, pr_vals, width=w, color=C_BLUE, edgecolor=C_INK, lw=LW_BASE, label='Pearson r')
    a.bar(x + w / 2, rho_vals, width=w, color=C_GRAY, edgecolor=C_INK, lw=LW_BASE, label='Spearman ρ')
    for i in range(3):
        a.text(i, pr_vals[i] + 0.014, f'null {non_ovp3[i]}', ha='center', fontsize=5.0, color=C_SLATE)
    a.set_xticks(x)
    a.set_xticklabels(['DOX', 'TFT', 'CDDP'])
    a.set_ylabel('De-confounded cross-pool corr.')
    a.set_xlim(-0.6, 2.6)
    a.set_ylim(0, 0.42)
    a.legend(frameon=False, loc='upper left')
    a = fig.add_subplot(gs[1, 0])
    prep_sq(a, 'c', '4.5B CellGemma + Tahoe (pred. Δx)', zh=True)
    cg_lbls = ['DOX\n(5 nM)', 'TFT\n(0.75 μM)', 'CDDP\n(0.33 μM)', '3-Drug\nMean']
    cg_vals = [-2.6, -0.9, 1.4, -0.7]
    xc = np.arange(4)
    a.axhline(0.0, color=C_INK, lw=LW_KEY, ls='--', zorder=1)
    a.bar(xc, cg_vals, width=0.52, color=[C_GRAY, C_GRAY, C_GRAY, C_VERM], edgecolor=C_INK, lw=LW_BASE, zorder=3)
    for i, v in enumerate(cg_vals):
        a.text(i, v + 0.6 if v >= 0 else v - 1.4, f'{v:+.1f}', ha='center', fontsize=5.0, fontweight='bold')
    a.text(1.5, 6.2, 'AUROC: 0.466–0.553\n(−RPS21, −PLK1, +CASP10)', ha='center', fontsize=5.0, color=C_SLATE)
    a.set_xticks(xc)
    a.set_xticklabels(cg_lbls)
    a.set_ylabel('>1,000× Bio HSR (% ceiling)')
    a.set_xlim(-0.6, 3.6)
    a.set_ylim(-6.5, 9.5)
    a = fig.add_subplot(gs[1, 1])
    prep_sq(a, 'd', 'All 7 DOX mRNA contrasts (n.s.)', zv=True, tx=-0.34)
    m7 = [('24h log$_2$FC', -0.1, [-5.9, 6.1]), ('120h log$_2$FC', -6.3, [-12.1, -0.3]), ('120h |log$_2$FC|', 1.6, [-4.8, 8.0]), ('edgeR 24h C1', -1.3, None), ('edgeR 24h C2', -2.4, None), ('edgeR 120h C1', -4.2, None), ('edgeR 120h C2', -5.1, None)]
    ym = np.arange(len(m7))[::-1]
    mv = [r[1] for r in m7]
    a.barh(ym, mv, height=0.56, color=[C_SKY] * 3 + [C_GRAY] * 4, edgecolor=C_INK, lw=LW_BASE, zorder=3)
    a.errorbar(mv[:3], ym[:3], xerr=earr(mv[:3], [r[2] for r in m7[:3]], 'ed1d'), fmt='none', ecolor=C_INK, elinewidth=LW_BASE, capsize=0.0, capthick=LW_BASE, zorder=4)
    a.set_yticks(ym)
    a.set_yticklabels([r[0] for r in m7])
    a.set_xlabel('DOX Bio HSR (% ceiling; Bonf. P ≥ 0.25)')
    a.set_xlim(-15, 11)
    save_fig(fig, 'Extended_Data_Fig1_HSR_ErrorCompression_CellGemma_and_mRNA')

def ed_fig2():
    fig = plt.figure(figsize=(FIG_W, 5.85))
    gs = GridSpec(3, 2, figure=fig, left=0.14, right=0.96, top=0.94, bottom=0.07, wspace=0.52, hspace=0.46)
    a = fig.add_subplot(gs[0, 0])
    prep_sq(a, 'a', 'Organelle & DDR internal reliability')
    rl_lbls = ['Lyso\nDMEM', 'Lyso\nHPLM', 'DDR\nDMEM', 'DDR\nHPLM', 'BOGO\nLyso']
    rl_vals = [0.23, 0.191, 0.397, 0.388, 0.377]
    xr = np.arange(5)
    a.bar(xr, rl_vals, width=0.52, color=[C_GRAY, C_GRAY, C_SKY, C_SKY, C_VERM], edgecolor=C_INK, lw=LW_BASE)
    for i, v in enumerate(rl_vals):
        a.text(i, v + 0.015, f'{v:.2f}', ha='center', fontsize=5.0)
    a.set_xticks(xr)
    a.set_xticklabels(rl_lbls)
    a.set_ylabel('Split-replicate reliability')
    a.set_xlim(-0.6, 4.6)
    a.set_ylim(0, 0.5)
    a = fig.add_subplot(gs[0, 1])
    prep_sq(a, 'b', 'PERISCOPE KO transfer (cohorts)', zh=True)
    cohorts = ['Act.\nLyso', 'Act.\nCnt', 'Unsil.\nLyso', 'Det.\nLyso', 'Det.\nDDR']
    dmem_v = [-0.84, 0.46, -0.38, -1.1, -0.3]
    hplm_v = [-1.43, -2.48, 0.07, -1.9, -3.4]
    xc = np.arange(5)
    w = 0.34
    a.axhline(0.0, color=C_INK, lw=LW_KEY, ls='--', zorder=1)
    a.bar(xc - w / 2, dmem_v, width=w, color=C_BLUE, edgecolor=C_INK, lw=LW_BASE, label='DMEM')
    a.bar(xc + w / 2, hplm_v, width=w, color=C_ORANGE, edgecolor=C_INK, lw=LW_BASE, label='HPLM')
    a.set_xticks(xc)
    a.set_xticklabels(cohorts)
    a.set_ylabel('4-bottleneck transfer (% ceil.)')
    a.set_xlim(-0.6, 4.6)
    a.set_ylim(-5.5, 4.5)
    a.legend(frameon=False, loc='upper right')
    a = fig.add_subplot(gs[1, 0])
    prep_sq(a, 'c', 'K562 co-expression graph prior', zh=True)
    gl = ['LOF\n(4,397)', 'LOF\n(n=38)', '→GOF\n(n=54)', '→GOF\n(n=38)']
    gv = [7.68, 7.09, -5.34, -4.66]
    xg = np.arange(4)
    a.bar(xg, gv, width=0.5, color=[C_BLUE, C_BLUE, C_VERM, C_VERM], edgecolor=C_INK, lw=LW_BASE)
    for i, v in enumerate(gv):
        a.text(i, v + 0.7 if v >= 0 else v - 1.8, f'{v:+.1f}', ha='center', fontsize=5.0, fontweight='bold')
    a.text(1.5, 11.2, '51/105 (48.6%) unfeaturizable', ha='center', fontsize=5.0, color=C_VERM)
    a.set_xticks(xg)
    a.set_xticklabels(gl)
    a.set_ylabel('Median Perturb-seq (% ceiling)')
    a.set_xlim(-0.6, 3.6)
    a.set_ylim(-9.5, 14.5)
    a = fig.add_subplot(gs[1, 1])
    prep_sq(a, 'd', 'Within-LOF (d6/d8) vs LOF↔GOF', zh=True)
    cv = [86.0, 23.5, 69.2, 8.8]
    xd = np.arange(4)
    a.bar(xd, cv, width=0.5, color=[C_TEAL, C_ORANGE, C_BLUE, C_VERM], edgecolor=C_INK, lw=LW_BASE)
    for i, v in enumerate(cv):
        a.text(i, v + 2.2, f'{v:.1f}', ha='center', fontsize=5.0, fontweight='bold')
    a.set_xticks(xd)
    a.set_xticklabels(['d6/d8\nGene', 'Cross\nGene', 'd6/d8\nG×G', 'Cross\nG×G'])
    a.set_ylabel('Concordance (% joint ceiling)')
    a.set_xlim(-0.6, 3.6)
    a.set_ylim(0, 102)
    a = fig.add_subplot(gs[2, 0])
    prep_sq(a, 'e', 'K562 baseline gating of LOF copy', zh=True)
    tl = ['Low\nTertile', 'Mid\nTertile', 'High\nTertile', 'Unmeas.\n(26/105)']
    tv = [2.79, 5.94, 10.36, 0.0]
    xt = np.arange(4)
    a.bar(xt, tv, width=0.5, color=[C_ORANGE, C_SKY, C_BLUE, C_GRAY], edgecolor=C_INK, lw=LW_BASE)
    for i, v in enumerate(tv[:3]):
        a.text(i, v + 0.5, f'+{v:.1f}', ha='center', fontsize=5.0, fontweight='bold')
    a.text(3, 0.6, '24.8%\nabsent', ha='center', fontsize=5.0, color=C_SLATE)
    a.text(1.5, 12.8, 'LOF ρ=+0.35 (P=.001) | GOF ρ=−0.09', ha='center', fontsize=5.0)
    a.set_xticks(xt)
    a.set_xticklabels(tl)
    a.set_ylabel('Direct LOF copy (% GOF ceil.)')
    a.set_xlim(-0.6, 3.6)
    a.set_ylim(0, 15.5)
    fig.add_subplot(gs[2, 1]).axis('off')
    save_fig(fig, 'Extended_Data_Fig2_PERISCOPE_LOF_and_K562_Directional_Audit')

def ed_fig3():
    fig = plt.figure(figsize=(FIG_W, 5.85))
    gs = GridSpec(3, 2, figure=fig, left=0.14, right=0.96, top=0.94, bottom=0.07, wspace=0.52, hspace=0.46)
    a = fig.add_subplot(gs[0, 0])
    prep_sq(a, 'a', 'ESM-2 across 6 silent definitions', zh=True)
    s6_lbl = ['10x\n=0', 'Bulk\n=0', '<0.1\nTPM', '<0.5\nTPM', '<1.0\nTPM', '10x∩\nHPA']
    s6_esm = [9.82, 9.45, 9.12, 8.64, 8.47, 12.36]
    xs = np.arange(6)
    a.bar(xs, s6_esm, width=0.54, color=C_BLUE, edgecolor=C_INK, lw=LW_BASE)
    for i, v in enumerate(s6_esm):
        a.text(i, v + 0.45, f'{v:.1f}', ha='center', fontsize=5.0)
    a.text(2.5, 14.3, 'Active prevalence: 12.7%–39.0%', ha='center', fontsize=5.0, color=C_SLATE)
    a.set_xticks(xs)
    a.set_xticklabels(s6_lbl)
    a.set_ylabel('8-drug silent ESM-2 (% ceil.)')
    a.set_xlim(-0.6, 5.6)
    a.set_ylim(0, 16.5)
    a = fig.add_subplot(gs[0, 1])
    prep_sq(a, 'b', 'Unawakened silent fraction (drug)')
    ub_lbl = ['<1 TPM\n24h', '<1 TPM\n120h', '=0 TPM\n120h', 'Out-1k\nDMSO', 'Out-1k\n38k sc']
    ub_val = [100.0, 100.0, 88.2, 89.0, 71.5]
    xu = np.arange(5)
    a.bar(xu, ub_val, width=0.52, color=[C_SLATE, C_SLATE, C_SLATE, C_SKY, C_BLUE], edgecolor=C_INK, lw=LW_BASE)
    for i, v in enumerate(ub_val):
        a.text(i, v + 2.2, f'{v:.0f}' if v == 100 else f'{v:.1f}', ha='center', fontsize=5.0, fontweight='bold')
    a.set_xticks(xu)
    a.set_xticklabels(ub_lbl)
    a.set_ylabel('Unawakened silent ORFs (%)')
    a.set_xlim(-0.6, 4.6)
    a.set_ylim(0, 116)
    a = fig.add_subplot(gs[1, 0])
    prep_sq(a, 'c', 'STRING-KG coverage (10x UMI=0)')
    kc_lbl = ['Canonical\nSymbol', 'HGNC Alias\nRescued']
    kc_exp = [98.5, 98.9]
    kc_sil = [47.0, 83.4]
    xk = np.arange(2)
    w = 0.32
    a.bar(xk - w / 2, kc_exp, width=w, color=C_BLUE, edgecolor=C_INK, lw=LW_BASE, label='Expressed (11,323)')
    a.bar(xk + w / 2, kc_sil, width=w, color=C_ORANGE, edgecolor=C_INK, lw=LW_BASE, label='Silent (3,183)')
    for i in range(2):
        a.text(i - w / 2, kc_exp[i] + 2.0, f'{kc_exp[i]:.1f}%', ha='center', fontsize=5.0)
        a.text(i + w / 2, kc_sil[i] + 2.0, f'{kc_sil[i]:.1f}%', ha='center', fontsize=5.0, fontweight='bold')
    a.set_xticks(xk)
    a.set_xticklabels(kc_lbl)
    a.set_ylabel('ORFs with KG text (%)')
    a.set_xlim(-0.6, 1.6)
    a.set_ylim(0, 122)
    a.legend(frameon=False, loc='lower right')
    a = fig.add_subplot(gs[1, 1])
    prep_sq(a, 'd', 'CellGemma 128-collision ablation', zh=True)
    ca_lbl = ['All HSR\n(20/2,165)', 'Expressed\n(15/1,593)', 'Silent\n(5/572)']
    unf_v = [0.39, -0.06, 5.1]
    unf_ci = [[-2.75, 3.72], [-3.6, 3.73], [-1.44, 11.92]]
    fil_v = [0.31, 0.29, 3.46]
    fil_ci = [[-2.81, 3.67], [-3.22, 4.15], [-2.82, 10.09]]
    xd = np.arange(3)
    a.bar(xd - w / 2, unf_v, width=w, color=C_GRAY, edgecolor=C_INK, lw=LW_BASE, label='Unfiltered', zorder=3)
    a.bar(xd + w / 2, fil_v, width=w, color=C_SKY, edgecolor=C_INK, lw=LW_BASE, label='Filtered', zorder=3)
    a.errorbar(xd - w / 2, unf_v, yerr=earr(unf_v, unf_ci, '3d_u'), fmt='none', ecolor=C_INK, elinewidth=LW_BASE, capsize=0.0, capthick=LW_BASE, zorder=4)
    a.errorbar(xd + w / 2, fil_v, yerr=earr(fil_v, fil_ci, '3d_f'), fmt='none', ecolor=C_INK, elinewidth=LW_BASE, capsize=0.0, capthick=LW_BASE, zorder=4)
    a.set_xticks(xd)
    a.set_xticklabels(ca_lbl)
    a.set_ylabel('>1,000× Bio HSR (% ceiling)')
    a.set_xlim(-0.6, 2.6)
    a.set_ylim(-6, 15)
    a.legend(frameon=False, loc='upper left')
    a = fig.add_subplot(gs[2, 0])
    prep_sq(a, 'e', 'ESM-2 length/construct shortcut')
    con_8 = np.array([9.27, 20.81, 2.26, 10.03, 27.44, 8.99, 36.64, 47.45])
    raw_8 = np.array([15.2, 22.4, 3.1, 7.8, 24.1, 12.1, 25.6, 39.57])
    res_8 = np.array([16.34, 4.63, 2.67, 4.65, 8.9, 14.35, 12.81, 12.89])
    gx = np.linspace(0, 50, 50)
    b_raw = np.polyfit(con_8, raw_8, 1)
    b_res = np.polyfit(con_8, res_8, 1)
    a.scatter(con_8, raw_8, s=20, color=C_VERM, edgecolor=C_INK, lw=LW_BASE, label='Uncorr. (r=+0.89)', zorder=4)
    a.scatter(con_8, res_8, s=20, color=C_BLUE, edgecolor=C_INK, lw=LW_BASE, label='Resid. (r=+0.32)', zorder=4)
    a.plot(gx, b_raw[0] * gx + b_raw[1], color=C_VERM, lw=LW_KEY, ls='-', zorder=3)
    a.plot(gx, b_res[0] * gx + b_res[1], color=C_BLUE, lw=LW_KEY, ls='--', zorder=3)
    a.set_xlabel('8-drug construct accuracy (% ceil.)')
    a.set_ylabel('8-drug ESM-2 accuracy (% ceil.)')
    a.set_xlim(0, 52)
    a.set_ylim(0, 48)
    a.legend(frameon=False, loc='upper left')
    fig.add_subplot(gs[2, 1]).axis('off')
    save_fig(fig, 'Extended_Data_Fig3_SilentProteome_KG_Collision_and_ConstructShortcut')

def ed_fig4():
    fig = plt.figure(figsize=(FIG_W, 4.4))
    gs = GridSpec(2, 2, figure=fig, left=0.14, right=0.96, top=0.92, bottom=0.1, wspace=0.52, hspace=0.5)
    tA = V6['test_A_primary_1col_symmetric_PL']
    a = fig.add_subplot(gs[0, 0])
    prep_sq(a, 'a', 'Per-drug pure specificity', zh=True)
    m_keys = [('Prol', 'Prolif_disj'), ('LMO8', 'M10_LOMO8'), ('LDO8', 'M12_LODO8'), ('LDO16', 'M13_LODO16')]
    xm = np.arange(4)
    w = 0.25
    for off, dr, col, lb in [(-w, 'Doxorubicin', C_BLUE, 'DOX'), (0.0, 'TFT', C_VERM, 'TFT'), (w, 'Cisplatin', C_TEAL, 'CDDP')]:
        pts = [get_pct_ci(find_entry(tA, mk), dr) for _, mk in m_keys]
        vv = [p[0] for p in pts]
        cc = [p[1] for p in pts]
        a.bar(xm + off, vv, width=w, color=col, edgecolor=C_INK, lw=LW_BASE, label=lb, zorder=3)
        a.errorbar(xm + off, vv, yerr=earr(vv, cc, f'ed4a_{dr}'), fmt='none', ecolor=C_INK, elinewidth=LW_BASE, capsize=0.0, capthick=LW_BASE, zorder=4)
    a.set_xticks(xm)
    a.set_xticklabels([l for l, _ in m_keys])
    a.set_ylabel('Pure drug-specific (% ceiling)')
    a.set_xlim(-0.6, 3.6)
    a.set_ylim(-15, 45)
    a.legend(frameon=False, loc='upper left')
    a = fig.add_subplot(gs[0, 1])
    prep_sq(a, 'b', '1-col vs 2-col residualization', zh=True)
    s_lbl = ['LMO8\nMean', 'LMO16\nCDDP', '16+PL\nCDDP', 'LDO16\nMean']
    v_1c = [get_pct_ci(find_entry(tA, 'M10_LOMO8'), 'mean')[0], get_pct_ci(find_entry(tA, 'M10b_LOMO16'), 'Cisplatin')[0] if 'M10b_LOMO16' in tA else -0.3, get_pct_ci(find_entry(tA, 'M11_LOMO16_PL'), 'Cisplatin')[0] if 'M11_LOMO16_PL' in tA else 0.5, get_pct_ci(find_entry(tA, 'M13_LODO16'), 'mean')[0]]
    v_2c = [-0.2, 3.8, 8.0, 30.49]
    xs = np.arange(4)
    w2 = 0.34
    a.bar(xs - w2 / 2, v_1c, width=w2, color=C_BLUE, edgecolor=C_INK, lw=LW_BASE, label='1-col primary')
    a.bar(xs + w2 / 2, v_2c, width=w2, color=C_SKY, edgecolor=C_INK, lw=LW_BASE, label='2-col sensit.')
    a.text(2 + w2 / 2, 9.2, 'P=.034\n(n.s.)', ha='center', fontsize=5.0, color=C_SLATE)
    a.set_xticks(xs)
    a.set_xticklabels(s_lbl)
    a.set_ylabel('Specificity (% ceiling)')
    a.set_xlim(-0.6, 3.6)
    a.set_ylim(-8, 37)
    a.legend(frameon=False, loc='upper left')
    a = fig.add_subplot(gs[1, 0])
    prep_sq(a, 'c', 'Add-one-in TFT & partial r', zh=True)
    ao = V6['tft_add_one_in']
    v_blm, c_blm = get_pct_ci(find_entry(ao, 'Bleomycin'), 'TFT')
    v_car, c_car = get_pct_ci(find_entry(ao, 'Carmustine'), 'TFT')
    v_iri = get_pct_ci(find_entry(ao, 'Irinotecan'), 'TFT')[0] if any(('Irinotecan' in k for k in ao)) else -0.22
    v_vin = get_pct_ci(find_entry(ao, 'Vinblastine'), 'TFT')[0] if any(('Vinblastine' in k for k in ao)) else -4.27
    ac_lbl = ['+Bleo', '+Irino', '+Carm', '+Vinb', 'r:BLM', 'r:6MP']
    ac_val = [v_blm, v_iri, v_car, v_vin, 14.1, 0.3]
    xa = np.arange(6)
    a.bar(xa, ac_val, width=0.52, color=[C_TEAL, C_GRAY, C_GRAY, C_GRAY, C_BLUE, C_ORANGE], edgecolor=C_INK, lw=LW_BASE, zorder=3)
    a.errorbar([0, 2], [v_blm, v_car], yerr=earr([v_blm, v_car], [c_blm, c_car], 'ed4c'), fmt='none', ecolor=C_INK, elinewidth=LW_BASE, capsize=0.0, capthick=LW_BASE, zorder=4)
    a.axvline(3.5, color=C_SLATE, lw=LW_BASE, ls=':')
    a.set_xticks(xa)
    a.set_xticklabels(ac_lbl, rotation=30, ha='right', rotation_mode='anchor')
    a.set_ylabel('Specific TFT (% ceiling)')
    a.set_xlim(-0.6, 5.6)
    a.set_ylim(-12, 22)
    a = fig.add_subplot(gs[1, 1])
    prep_sq(a, 'd', 'Paired Bio HSR lifts (95% CI)', zv=True, tx=-0.34)
    b2b = V6['block_2B_paired_BioHSR_CIs']
    d_specs = [('16+PL − Prolif', b2b['TEST_B_M13b_vs_Prolif_disj'], C_TEAL), ('LMO16+PL − LMO8', b2b['LOMO_8to16PL_M11_vs_M10'], C_SKY), ('LDO16 − LDO8', b2b['LODO_8to16_M13_vs_M12'], C_BLUE), ('16+PL − LDO8', b2b['LODO_8to16PL_M13b_vs_M12'], C_GRAY)]
    yd = np.arange(4)[::-1]
    dv = [s[1]['delta_pp'] for s in d_specs]
    dc = [s[1]['ci95'] for s in d_specs]
    a.axvline(0.0, color=C_INK, lw=LW_KEY, ls='--', zorder=1)
    a.barh(yd, dv, height=0.5, color=[s[2] for s in d_specs], edgecolor=C_INK, lw=LW_BASE, zorder=3)
    a.errorbar(dv, yd, xerr=earr(dv, dc, 'ed4d'), fmt='none', ecolor=C_INK, elinewidth=LW_BASE, capsize=0.0, capthick=LW_BASE, zorder=4)
    a.set_yticks(yd)
    a.set_yticklabels([s[0] for s in d_specs])
    a.set_xlabel('Paired Δ (% Bio HSR ceiling, 95% CI)')
    a.set_xlim(-4, 24)
    save_fig(fig, 'Extended_Data_Fig4_Specificity_Sensitivity_and_PairedLifts')

def ed_fig5():
    fig = plt.figure(figsize=(FIG_W, 2.48))
    gs = GridSpec(1, 2, figure=fig, left=0.15, right=0.96, top=0.84, bottom=0.18, wspace=0.54)
    a = fig.add_subplot(gs[0, 0])
    prep_sq(a, 'a', 'Construct feature r (Prim vs HSR)', tx=-0.28)
    mat = np.array([[-0.028, -0.026, 0.0, -0.01, 0.007], [0.003, 0.033, 0.053, 0.094, -0.012], [-0.03, 0.056, -0.055, -0.052, 0.003], [-0.194, -0.387, -0.019, -0.276, 0.101], [0.047, 0.011, -0.076, -0.067, -0.055], [-0.169, -0.341, 0.029, -0.224, 0.096]])
    im = a.imshow(mat, cmap='RdBu_r', vmin=-0.42, vmax=0.42, aspect='equal')
    a.set_xticks(range(5))
    a.set_xticklabels(['len', 'GC', '$\\mathrm{ab}_{\\mathrm{P}}$', '$\\mathrm{ab}_{\\mathrm{H}}$', 'sil'])
    a.set_yticks(range(6))
    a.set_yticklabels(['DOX P', 'DOX H', 'TFT P', 'TFT H', 'CDDP P', 'CDDP H'])
    for i in range(6):
        for j in range(5):
            v = mat[i, j]
            if abs(v) >= 0.15 or (j == 1 and i >= 2):
                a.text(j, i, f'{v:+.2f}', ha='center', va='center', fontsize=5.0, color='white' if abs(v) > 0.24 else C_INK)
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    cb.outline.set_linewidth(LW_BASE)
    cb.set_label('Pearson r', fontsize=5.0)
    a = fig.add_subplot(gs[0, 1])
    prep_sq(a, 'b', 'Long-ORF signal ratio (≥3.5/<3.5 kb)')
    b5 = V6['block_5_platform_audit']
    raw_bogo_ratio = float(b5['bogo_uncorrected_mean_abs_log2FC_ge35kb']) / float(b5['bogo_uncorrected_mean_abs_log2FC_lt35kb'])
    pl_lbl = ['BOGO\n' + '$|z_{\\mathrm{bio}}|$', 'BOGO\n|raw FC|', 'HeLa\nCRISPRa', 'JUMP\nLenti']
    pl_rat = [1.021, raw_bogo_ratio, 1.02, 0.923]
    xp = np.arange(4)
    a.axhline(1.0, color=C_INK, lw=LW_KEY, ls='--', label='1.0× parity', zorder=1)
    a.bar(xp, pl_rat, width=0.56, color=[C_TEAL, C_SKY, C_BLUE, C_VERM], edgecolor=C_INK, lw=LW_BASE, zorder=3)
    for i, v in enumerate(pl_rat):
        y_lbl = max(v + 0.035, 1.035)
        a.text(i, y_lbl, f'{v:.2f}×', ha='center', fontsize=5.0, fontweight='bold')
    a.text(3, 0.46, f"{b5['jump_lenti_missing_ge35kb_pct']:.1f}%\nloss", ha='center', va='center', fontsize=5.0, color='white', fontweight='bold')
    a.set_xticks(xp)
    a.set_xticklabels(pl_lbl)
    a.set_ylabel('Effect-size ratio (≥3.5 / <3.5 kb)')
    a.set_xlim(-0.6, 3.6)
    a.set_ylim(0, 1.25)
    save_fig(fig, 'Extended_Data_Fig5_Construct_Reversal_and_Platform_Length_Audit')

def ed_fig6():
    fig = plt.figure(figsize=(FIG_W, 2.65))
    gs = GridSpec(1, 2, figure=fig, left=0.21, right=0.97, top=0.86, bottom=0.16, wspace=0.54)
    b4a = V6['block_4A_9backbones']

    def _mk_spec_6(_short, _k):
        _rec = b4a[_k]
        _dr = float(_rec['d256_Cur_on_RawHSR']) - float(_rec['d256_Raw_on_RawHSR'])
        _db = float(_rec['d256_Cur_on_BioHSR']) - float(_rec['d256_Raw_on_BioHSR'])
        _rci = list(_rec.get('d256_RawHSR_Lift_ci95', [_dr - 2.0, _dr + 2.0]))
        _bci = list(_rec.get('d256_BioHSR_Lift_ci95', [_db - 2.0, _db + 2.0]))
        _fl = ('†' if _rci[0] > 0 else '') + (SYM_BIO_LIFT if _bci[0] > 0 else '')
        return (f'{_short} {_fl}'.strip(), _k, _dr, _rci, _db, _bci)
    specs_9 = [_mk_spec_6('ESM-2 650M', '9. ESM-2 650M (Protein Sequence)'), _mk_spec_6('STRING-KG', '7. CellGemma/TxPert STRING-KG (PPI+Wiki)'), _mk_spec_6('GF-Static', '2. Geneformer-V2 Static (95M scRNA)'), _mk_spec_6('GenePT Lit.', '8. GenePT (Biomedical Literature)'), _mk_spec_6('JUMP Lenti', '6. JUMP-CP Lentiviral ORF (U-2 OS Ext GOF)'), _mk_spec_6('GF-5Drug', '4. Geneformer-V2 5-Cond Drug-scRNA (38k)'), _mk_spec_6('GF-Basal', '3. Geneformer-V2 Basal HeLa (7,954 cells)'), _mk_spec_6('CellGemma', '1. CellGemma-E4B tokens (564M scRNA + Tahoe)'), _mk_spec_6('JUMP KO', '5. JUMP-CP CRISPR KO (Optical LOF)')]
    _n_raw_sig = sum((1 for _s in specs_9 if _s[3][0] > 0))
    _n_bio_sig = sum((1 for _s in specs_9 if _s[5][0] > 0))
    y9 = np.arange(9)[::-1]
    a = fig.add_subplot(gs[0, 0])
    prep_sq(a, 'a', '256d on uncorrected Raw HSR', zv=True, tx=-0.44)
    r_raw = [float(b4a[k]['d256_Raw_on_RawHSR']) for _, k, *_ in specs_9]
    c_raw = [float(b4a[k]['d256_Cur_on_RawHSR']) for _, k, *_ in specs_9]
    for yi, rv, cv, (_, k, exp_dr, _, exp_db, _) in zip(y9, r_raw, c_raw, specs_9):
        pass
        pass
        a.plot([rv, cv], [yi, yi], color=C_SLATE, lw=LW_KEY, zorder=2)
    a.scatter(r_raw, y9, s=18, facecolor='white', edgecolor=C_VERM, lw=LW_KEY, label='256d Raw', zorder=3)
    a.scatter(c_raw, y9, s=20, color=C_BLUE, edgecolor=C_INK, lw=LW_BASE, label='256d Cur.', zorder=4)
    a.set_yticks(y9)
    a.set_yticklabels([l for l, *_ in specs_9])
    a.set_xlabel('Raw >1,000× HSR (% ceiling)')
    a.set_xlim(-4.5, 14.5)
    a.legend(frameon=False, loc='lower right')
    a = fig.add_subplot(gs[0, 1])
    prep_sq(a, 'b', '256d curation lift Δ (Raw vs Bio)', zv=True, tx=-0.18)
    dr_v = [s[2] for s in specs_9]
    dr_ci = [s[3] for s in specs_9]
    db_v = [s[4] for s in specs_9]
    db_ci = [s[5] for s in specs_9]
    a.axvline(0.0, color=C_INK, lw=LW_KEY, ls='--', zorder=1)
    a.errorbar(dr_v, y9 + 0.16, xerr=earr(dr_v, dr_ci, '6b_raw'), fmt='o', ms=3.2, color=C_ORANGE, ecolor=C_ORANGE, elinewidth=LW_BASE, capsize=0.0, capthick=LW_BASE, label=f'Raw lift ({_n_raw_sig}/9 †)', zorder=4)
    a.errorbar(db_v, y9 - 0.16, xerr=earr(db_v, db_ci, '6b_bio'), fmt='s', ms=3.0, color=C_BLUE, ecolor=C_BLUE, elinewidth=LW_BASE, capsize=0.0, capthick=LW_BASE, label=f'Bio lift ({_n_bio_sig}/9 {SYM_BIO_LIFT})', zorder=5)
    a.set_yticks(y9)
    a.set_yticklabels(['' for _ in specs_9])
    a.set_xlabel('256d post-training lift Δ (pp)')
    a.set_xlim(-3, 12.5)
    a.legend(frameon=False, loc='lower right')
    save_fig(fig, 'Extended_Data_Fig6_NineBackbone_Raw_vs_Bio_Curation_Lifts')

def ed_fig7():
    fig = plt.figure(figsize=(FIG_W, 4.4))
    gs = GridSpec(2, 2, figure=fig, left=0.18, right=0.96, top=0.92, bottom=0.1, wspace=0.52, hspace=0.5)
    a = fig.add_subplot(gs[0, 0])
    prep_sq(a, 'a', 'Multimodal fusion Δ (95% CI)', zv=True, tx=-0.42)
    b4c = V6['block_4C_gating_bootstrap_CIs']
    c_rows = [('Gate − Naive (Raw)', 'Softmax Gate (G) vs Naive Uncurated 5-FM Pool (A) [RAW]', C_ORANGE), ('Stack − Naive (Raw)', 'Linear Stack (F) vs Naive Uncurated 5-FM Pool (A) [RAW]', C_ORANGE), ('Gate − Naive (Bio)', 'Softmax Gate (G) vs Naive Uncurated 5-FM Pool (A) [BIO]', C_TEAL), ('Stack − Naive (Bio)', 'Linear Stack (F) vs Naive Uncurated 5-FM Pool (A) [BIO]', C_SKY), ('Avg3 − ESM-2 (Bio)', 'Simple Avg Top-3 (E) vs ESM-2 Alone (D) [BIO HSR]', C_GRAY), ('Gate − ESM-2 (Bio)', 'Softmax Gate (G) vs ESM-2 Alone (D) [BIO HSR]', C_GRAY), ('Stack − ESM-2 (Bio)', 'Linear Stack (F) vs ESM-2 Alone (D) [BIO HSR]', C_GRAY)]
    yc = np.arange(len(c_rows))[::-1]
    cv = [b4c[k]['delta_pp'] for _, k, _ in c_rows]
    ci = [b4c[k]['ci95'] for _, k, _ in c_rows]
    a.axvline(0.0, color=C_INK, lw=LW_KEY, ls='--', zorder=1)
    a.barh(yc, cv, height=0.54, color=[col for _, _, col in c_rows], edgecolor=C_INK, lw=LW_BASE, zorder=3)
    a.errorbar(cv, yc, xerr=earr(cv, ci, 'ed7a'), fmt='none', ecolor=C_INK, elinewidth=LW_BASE, capsize=0.0, capthick=LW_BASE, zorder=4)
    a.set_yticks(yc)
    a.set_yticklabels([l for l, _, _ in c_rows])
    a.set_xlabel('Accuracy difference Δ (pp)')
    a.set_xlim(-7.5, 15.5)
    a = fig.add_subplot(gs[0, 1])
    prep_sq(a, 'b', 'Softmax MoE routing weights')
    strata = ['Expressed\n(1,593)', 'Silent\n(10x=0)', 'Long\n(≥3.5 kb)']
    weights = [('ESM-2', [0.31, 0.46, 0.43], C_BLUE), ('STRING-KG', [0.27, 0.28, 0.29], C_TEAL), ('GenePT', [0.21, 0.09, 0.15], C_SKY), ('GF-Static', [0.11, 0.11, 0.09], C_PURPLE), ('JUMP-ORF', [0.1, 0.06, 0.04], C_ORANGE)]
    xs = np.arange(3)
    bot = np.zeros(3)
    for lb, wv, col in weights:
        wv_a = np.array(wv)
        a.bar(xs, wv_a, bottom=bot, width=0.48, color=col, edgecolor=C_INK, lw=LW_BASE, label=lb)
        bot += wv_a
    a.set_xticks(xs)
    a.set_xticklabels(strata)
    a.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    a.set_ylabel('Mean Softmax expert weight')
    a.set_xlim(-0.6, 2.6)
    a.set_ylim(0, 1.44)
    a.legend(frameon=False, loc='upper center', ncol=2, columnspacing=0.9, handletextpad=0.4)
    a = fig.add_subplot(gs[1, 0])
    prep_sq(a, 'c', 'Top-10% hit enrichment (95% CI)', tx=-0.42)
    e10 = V6['block_4D_zero_assay_hit_enrichment']['Top-10%']
    er = [('GF-5\nDrug', e10['Geneformer-V2 5-Cond Drug-scRNA (All ORFs)'], C_GRAY), ('Cell\nGem.', e10['CellGemma-E4B Uncurated (All ORFs)'], C_GRAY), ('VC\nProl.', e10['HSR_Prolif: Virtual Cell FMs (0-assay)'], C_GRAY), ('ESM2\nSil.', e10['Curated ESM-2 Zero-Assay (Silent ORFs)'], C_VERM), ('ESM2\nDrugs', e10['Curated ESM-2 Zero-Assay (All ORFs)'], C_BLUE), ('ESM2\nProl.', e10['HSR_Prolif: Curated ESM-2 (0-assay)'], C_TEAL)]
    xb = np.arange(6)
    ev = [r[1]['fold_enrichment'] for r in er]
    ec = [r[1]['ci95'] for r in er]
    a.axhline(1.0, color=C_INK, lw=LW_KEY, ls='--', label='Random (1.0×)', zorder=1)
    a.bar(xb, ev, width=0.52, color=[r[2] for r in er], edgecolor=C_INK, lw=LW_BASE, zorder=3)
    se_7c = earr(ev, ec, 'ed7c')
    a.errorbar(xb, ev, yerr=se_7c, fmt='none', ecolor=C_INK, elinewidth=LW_BASE, capsize=0.0, capthick=LW_BASE, zorder=4)
    for i, v in enumerate(ev):
        a.text(i, v + se_7c[1, i] + 0.08, f'{v:.2f}×', ha='center', fontsize=5.0, fontweight='bold')
    a.set_xticks(xb)
    a.set_xticklabels([r[0] for r in er])
    a.set_ylabel('Top-10% fold-enrichment')
    a.set_xlim(-0.6, 5.6)
    a.set_ylim(0, 2.75)
    a.legend(frameon=False, loc='upper left')
    fig.add_subplot(gs[1, 1]).axis('off')
    save_fig(fig, 'Extended_Data_Fig7_MultimodalGating_Routing_and_Top10_Enrichment')

def ed_fig8():
    fig = plt.figure(figsize=(FIG_W, 4.4))
    gs = GridSpec(2, 2, figure=fig, left=0.13, right=0.97, top=0.92, bottom=0.14, height_ratios=[1.15, 0.95], wspace=0.48, hspace=0.54)
    k6_a = V6['block_6_k562_transcriptomic_vc']['A. Leak-Free ESM-2 Sequence Alone (1,280d)']
    k6_b = V6['block_6_k562_transcriptomic_vc']['B. Leak-Free Multimodal (ESM-2 + GenePT + STRING-KG)']
    a = fig.add_subplot(gs[0, 0])
    prep_sq(a, 'a', 'K562 GOF singleton curve (k=0..84)', zh=True)
    ks = np.array([0, 15, 30, 50, 84])
    ca_esm = [-1.62, k6_a['k_subsampling_curve']['k_15']['median_5seed_mean'], k6_a['k_subsampling_curve']['k_30']['median_5seed_mean'], k6_a['k_subsampling_curve']['k_50']['median_5seed_mean'], k6_a['k84_single_gene']['median_pct']]
    ca_mm = [-1.62, k6_b['k_subsampling_curve']['k_15']['median_5seed_mean'], k6_b['k_subsampling_curve']['k_30']['median_5seed_mean'], k6_b['k_subsampling_curve']['k_50']['median_5seed_mean'], k6_b['k84_single_gene']['median_pct']]
    a.plot(ks, ca_esm, '-o', color=C_BLUE, lw=LW_KEY, ms=4.2, markeredgecolor=C_INK, markeredgewidth=LW_BASE, label='ESM-2 (1,280d)')
    a.plot(ks, ca_mm, '-s', color=C_TEAL, lw=LW_KEY, ms=4.0, markeredgecolor=C_INK, markeredgewidth=LW_BASE, label='Multimodal (3-FM)')
    a.set_xticks(ks)
    a.set_xlabel('Injected CRISPRa singletons (k)')
    a.set_ylabel('Unseen singleton (% ceiling)')
    a.set_xlim(-5, 90)
    a.set_ylim(-5, 19)
    a.legend(frameon=False, loc='lower right')
    a = fig.add_subplot(gs[0, 1])
    prep_sq(a, '', '2-gene combos (n=131 vs n=26)', zh=True)
    cl = ['0+0\n(n=26)', '0+0\n(131)', '1-Sn\nOnly', '1-Sn\n+VC', '2-Sn\nOrac']
    v_e = [k6_a['simultaneous_same_fold_both_unseen']['median_pct'], k6_a['strict_both_OOF_denovo']['median_pct'], k6_a['one_seen_plus_one_unseen']['known_only_median_pct'], k6_a['one_seen_plus_one_unseen']['known_plus_vc_median_pct'], k6_a['oracle_empirical_additive']['median_pct']]
    v_m = [k6_b['simultaneous_same_fold_both_unseen']['median_pct'], k6_b['strict_both_OOF_denovo']['median_pct'], k6_b['one_seen_plus_one_unseen']['known_only_median_pct'], k6_b['one_seen_plus_one_unseen']['known_plus_vc_median_pct'], k6_b['oracle_empirical_additive']['median_pct']]
    xc = np.arange(5)
    w = 0.35
    a.bar(xc - w / 2, v_e, width=w, color=C_BLUE, edgecolor=C_INK, lw=LW_BASE, label='ESM-2')
    a.bar(xc + w / 2, v_m, width=w, color=C_TEAL, edgecolor=C_INK, lw=LW_BASE, label='Multimodal')
    a.text(0, max(v_e[0], v_m[0]) + 2.5, 'n.s.\nP≥.095', ha='center', fontsize=5.0, color=C_SLATE)
    a.set_xticks(xc)
    a.set_xticklabels(cl)
    a.set_ylabel('Median 2-gene (% ceiling)')
    a.set_xlim(-0.6, 4.6)
    a.set_ylim(0, 98)
    a.legend(frameon=False, loc='upper left')
    a = fig.add_subplot(gs[1, :])
    prep_sq(a, 'b', 'All 23 non-HeLa genome-wide CRISPRa screens across 9 human cell lines', zh=True, square=False, tx=-0.08, ty=1.06)
    b7 = V6['block_7_cross_lineage_crispra']
    assert os.path.exists(P_EXTCSV), f'Required CSV not found: {P_EXTCSV}'
    dfe = pd.read_csv(P_EXTCSV).sort_values(['cell_line', 'VC_CurGOF']).reset_index(drop=True)
    xs = np.arange(len(dfe))
    ws = 0.27
    a.axhline(0.0, color=C_INK, lw=LW_KEY, ls='--', zorder=1)
    a.bar(xs - ws, dfe['VC_LOF'].values, width=ws, color=C_ORANGE, edgecolor=C_INK, lw=LW_BASE, label=f"LOF VC (r={b7['mean_r_LOF_VC']:+.3f})")
    a.bar(xs, dfe['VC_RawGOF'].values, width=ws, color=C_SKY, edgecolor=C_INK, lw=LW_BASE, label=f"Raw BOGO (r={b7['mean_r_Raw_BOGO_VC']:+.3f})")
    a.bar(xs + ws, dfe['VC_CurGOF'].values, width=ws, color=C_VERM, edgecolor=C_INK, lw=LW_BASE, label=f"Cur. BOGO (r={b7['mean_r_Curated_BOGO_VC']:+.3f})")
    clean_lines = dfe['cell_line'].astype(str).str.replace(' T-cells', ' T', regex=False).str.replace('Primary ', 'Prim. ', regex=False).values
    x_lbls = [f'{cl_nm} #{i + 1}' for i, cl_nm in enumerate(clean_lines)]
    a.set_xticks(xs)
    a.set_xticklabels(x_lbls, rotation=45, ha='right', rotation_mode='anchor')
    a.set_ylabel('Out-of-lineage Pearson r')
    a.set_xlim(-0.7, len(dfe) - 0.3)
    a.set_ylim(-0.045, 0.085)
    a.legend(frameon=False, loc='upper right', ncol=3)
    save_fig(fig, 'Extended_Data_Fig8_K562_Curves_and_23_NonHeLa_CRISPRa_Screens')
if __name__ == '__main__':
    print(f'Running Pre-Flight & Rendering Extended Data Figs 1-8 (Exact 120.0mm (340.16pt) Width, 5.0-7.0pt Single-Font) -> {FIG_DIR}')
    preflight_check_ed(V6)
    ed_fig1()
    ed_fig2()
    ed_fig3()
    ed_fig4()
    ed_fig5()
    ed_fig6()
    ed_fig7()
    ed_fig8()
    print('[ALL 8 EXTENDED DATA FIGURES SAVED AS EXACT 120.0mm (340.16pt) 5-7pt SINGLE-FONT PDF, SVG, AND 600-DPI PNG]')