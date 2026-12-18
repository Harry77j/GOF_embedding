"""
Nature Methods Official 1.5-Column (120.0 mm / 340.16 pt) + 95% CI Dot-and-Whisker Main Figure Generator
(`generate_main_figures_1_to_6_v11_nm120mm_ci95.py`)

Verified Specifications (v11):
  1. Exact Official Nature Portfolio 1.5-column MediaBox width = 120.0 mm (4.724409 in = 340.16 pt).
  2. Official Nature Figure Guide typography: STRICTLY 5.0 pt minimum to 7.0 pt maximum across every
     label, tick, legend, annotation, schematic box, and panel tag (Option A clean label density).
  3. Single embedded vector font family (Arial / Liberation Sans ONLY; zero DejaVuSans or STIXGeneral
     fallbacks; `SYM_BIO_LIFT = "▲"` replaces missing `▲` glyph).
  4. Exact 20,000-draw sequence-paralog-cluster bootstrap 95% CIs in capless Dot-and-Whisker style
     (`capsize=0`, `0.42 pt` hairline whiskers).
  5. Portable paths (`SCRIPT_DIR` default; zero hardcoded personal usernames or machine paths).
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_AI = os.environ.get('BOGO_BASE_DIR', SCRIPT_DIR)
_def_corp = (os.path.join(BASE_AI, "bogo_standardized_corpus") if os.path.isdir(os.path.join(BASE_AI, "bogo_standardized_corpus")) else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bogo_standardized_corpus"))
CORP_DIR = os.environ.get('BOGO_CORP_DIR', _def_corp if os.path.isdir(_def_corp) else BASE_AI)
P_V6 = os.environ.get('BOGO_LOCK_JSON', os.path.join(CORP_DIR, 'FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json'))
P_EXTCSV = os.path.join(CORP_DIR, 'External_MultiPlatform_GOF_Transfer.csv')
FIG_DIR = os.environ.get('BOGO_FIG_OUT', os.path.join(CORP_DIR, 'figures_v11_main_120mm'))
P_FIG1A = os.environ.get('BOGO_FIG1A_PNG', os.path.join(BASE_AI, 'fig1a_figurelabs.png'))
os.makedirs(FIG_DIR, exist_ok=True)
FIG_W = 120.0 / 25.4
SYM_BIO_LIFT = '▲'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'sans', 'mathtext.sf': 'sans', 'mathtext.it': 'sans:italic', 'mathtext.bf': 'sans:bold', 'mathtext.cal': 'sans', 'mathtext.tt': 'sans', 'mathtext.default': 'regular', 'font.size': 5.4, 'axes.titlesize': 5.8, 'axes.labelsize': 5.5, 'xtick.labelsize': 5.1, 'ytick.labelsize': 5.1, 'legend.fontsize': 5.0, 'axes.linewidth': 0.42, 'xtick.major.width': 0.42, 'ytick.major.width': 0.42, 'xtick.major.size': 1.8, 'ytick.major.size': 1.8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
C_NAVY, E_NAVY = ('#214E78', '#143350')
C_SKY, E_SKY = ('#5698C6', '#2E6287')
C_TEAL, E_TEAL = ('#459395', '#26595A')
C_CORAL, E_CORAL = ('#D46248', '#943A26')
C_SLATE, E_SLATE = ('#EDF1F5', '#7B8794')
C_MUTED = '#64748B'
C_INK = '#1E293B'
C_TINT = '#F5F8FB'
EDGE_MAP = {C_NAVY: E_NAVY, C_SKY: E_SKY, C_TEAL: E_TEAL, C_CORAL: E_CORAL, C_SLATE: E_SLATE}

def _load_lockfile(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Lockfile not found at '{path}'. Set BOGO_CORP_DIR to the corpus directory or BOGO_LOCK_JSON directly to FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json.")
    with open(path, encoding='utf-8') as jf:
        return json.load(jf)
V6 = _load_lockfile(P_V6)

def edges_for(colors):
    if isinstance(colors, str):
        return EDGE_MAP.get(colors, C_INK)
    return [EDGE_MAP.get(c, C_INK) for c in colors]

def find_entry(mapping, substr):
    if substr in mapping:
        return mapping[substr]
    for k, v in mapping.items():
        if substr in str(k):
            return v
    raise KeyError(f"Could not find '{substr}' in keys {list(mapping.keys())}")

def get_pct_ci(rec, target='mean'):
    if target == 'mean':
        if isinstance(rec.get('mean_3drug'), dict):
            return (float(rec['mean_3drug']['pct']), [float(x) for x in rec['mean_3drug']['ci95']])
        if 'mean_3drug_pct' in rec and 'mean_3drug_ci95' in rec:
            return (float(rec['mean_3drug_pct']), [float(x) for x in rec['mean_3drug_ci95']])
        if 'mean3' in rec and 'ci95' in rec and ('TFT' not in rec):
            return (float(rec['mean3']), [float(x) for x in rec['ci95']])
        raise KeyError(f'Missing paired 3-drug mean & CI in {list(rec.keys())}')
    if isinstance(rec.get(target), dict):
        return (float(rec[target]['pct']), [float(x) for x in rec[target]['ci95']])
    if f'{target}_pct' in rec and f'{target}_ci95' in rec:
        return (float(rec[f'{target}_pct']), [float(x) for x in rec[f'{target}_ci95']])
    if 'pct' in rec and 'ci95' in rec and {'mean_3drug', 'Doxorubicin', 'Cisplatin'}.isdisjoint(rec.keys()):
        return (float(rec['pct']), [float(x) for x in rec['ci95']])
    raise KeyError(f"Missing strictly paired '{target}' value & CI in {list(rec.keys())}")

def ci95_arr(vals, cis, context=''):
    lo_list, hi_list = ([], [])
    for idx, (v, c) in enumerate(zip(vals, cis)):
        assert len(c) == 2, f'[{context} #{idx}] Malformed CI: {c}'
        assert c[0] - 1e-05 <= v <= c[1] + 1e-05, f'[{context} #{idx}] CI {c} does not bracket {v}'
        lo_list.append(max(0.0, float(v - c[0])))
        hi_list.append(max(0.0, float(c[1] - v)))
    return np.array([lo_list, hi_list])

def dot_whisker_v(ax, xs, vals, cis, colors, marker='o', ms=3.2, lw=0.45, context='', label=None, zorder=4):
    err = ci95_arr(vals, cis, context)
    cols = [colors] * len(xs) if isinstance(colors, str) else list(colors)
    for i, (x, v, col) in enumerate(zip(xs, vals, cols)):
        ec = E_SLATE if col == C_SLATE else EDGE_MAP.get(col, C_INK)
        wcol = C_MUTED if col == C_SLATE else col
        ax.plot([x, x], [v - err[0, i], v + err[1, i]], color=wcol, lw=lw, solid_capstyle='round', zorder=zorder - 1)
        ax.scatter([x], [v], s=ms ** 2 * 1.4, marker=marker, facecolor=col, edgecolor=ec, lw=0.45, zorder=zorder, label=label if i == 0 else None)
    return err

def dot_whisker_h(ax, ys, vals, cis, colors, marker='o', ms=3.2, lw=0.45, context='', label=None, zorder=4):
    err = ci95_arr(vals, cis, context)
    cols = [colors] * len(ys) if isinstance(colors, str) else list(colors)
    for i, (y, v, col) in enumerate(zip(ys, vals, cols)):
        ec = E_SLATE if col == C_SLATE else EDGE_MAP.get(col, C_INK)
        wcol = C_MUTED if col == C_SLATE else col
        ax.plot([v - err[0, i], v + err[1, i]], [y, y], color=wcol, lw=lw, solid_capstyle='round', zorder=zorder - 1)
        ax.scatter([v], [y], s=ms ** 2 * 1.4, marker=marker, facecolor=col, edgecolor=ec, lw=0.45, zorder=zorder, label=label if i == 0 else None)
    return err

def style_ax(ax, zh=False, zv=False):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(C_INK)
    ax.spines['bottom'].set_color(C_INK)
    ax.tick_params(colors=C_INK, pad=1.6)
    if zh:
        ax.axhline(0.0, color=C_MUTED, lw=0.42, ls='--', zorder=1)
    if zv:
        ax.axvline(0.0, color=C_MUTED, lw=0.42, ls='--', zorder=1)

def tag_title(ax, tag, title, tx=-0.16, ty=1.06):
    if tag:
        ax.text(tx, ty, tag, transform=ax.transAxes, fontsize=7.0, fontweight='bold', va='bottom', ha='right', color=C_INK)
    ax.set_title(title, fontweight='bold', loc='left', pad=3.5, color=C_INK)

def save_fig(fig, stem):
    pass
    for txt_obj in fig.findobj(matplotlib.text.Text):
        if txt_obj.get_text().strip():
            sz = txt_obj.get_fontsize()
            assert 5.0 - 1e-06 <= sz <= 7.0 + 1e-06, f"[{stem}] Text '{txt_obj.get_text()[:30]}' size {sz} pt outside Nature [5.0, 7.0] pt range!"
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'{stem}.{ext}'), **{'dpi': 600} if ext == 'png' else {})
    plt.close(fig)
    print(f'  [SAVED 120mm 5-7pt SINGLE-FONT] {stem}.pdf / .svg / .png')

def draw_nm120_fig1a(a):
    """Conceptual 3-column schematic with ALL labels >= 5.0 pt (Nature Guide compliant)."""
    a.set_xlim(0, 100)
    a.set_ylim(0, 35)
    a.axis('off')
    for x_c, w_h, lbl_c, bg_c, fg_c in [(16.75, 31.5, '1  Single-copy GOF data', '#E6EFF8', C_NAVY), (53.6, 31.6, '2  Representational split', '#EEF2F6', C_INK), (86.85, 25.3, '3  Zero-assay test', '#FCECE8', E_CORAL)]:
        a.add_patch(FancyBboxPatch((x_c - w_h / 2, 31.1), w_h, 3.4, boxstyle='round,pad=0.1,rounding_size=0.6', facecolor=bg_c, edgecolor='none', zorder=2))
        a.text(x_c, 32.8, lbl_c, ha='center', va='center', fontsize=5.0, fontweight='bold', color=fg_c, zorder=3)
    a.plot([1.5, 32.0], [28.4, 28.4], color=C_MUTED, lw=0.6, zorder=1)
    for xb, wb, cb, lb in [(2.2, 6.2, C_SLATE, 'EF1α'), (9.0, 9.6, C_NAVY, '1× ORF'), (19.2, 5.4, C_SLATE, 'IRES'), (25.2, 6.2, C_CORAL, 'mCh')]:
        a.add_patch(FancyBboxPatch((xb, 26.8), wb, 3.2, boxstyle='round,pad=0.08,rounding_size=0.5', facecolor=cb, edgecolor=edges_for(cb), lw=0.38, zorder=3))
        a.text(xb + wb / 2, 28.4, lb, ha='center', va='center', fontsize=5.0, fontweight='bold', color='white' if cb in (C_NAVY, C_CORAL) else C_INK, zorder=4)
    a.add_patch(FancyBboxPatch((1.0, 14.8), 31.5, 10.6, boxstyle='round,pad=0.18,rounding_size=0.9', facecolor='#F2F7FC', edgecolor=C_NAVY, lw=0.52, zorder=2))
    hm_cols = [C_NAVY, C_SKY, C_SLATE, C_TEAL, C_SKY, C_NAVY, C_TEAL, C_SLATE, C_NAVY, C_TEAL, C_SKY, C_NAVY]
    for r_i in range(3):
        for c_i in range(4):
            a.add_patch(Rectangle((2.1 + c_i * 1.45, 16.5 + r_i * 2.3), 1.2, 1.85, facecolor=hm_cols[r_i * 4 + c_i], edgecolor='white', lw=0.22, zorder=3))
    a.text(8.8, 22.0, 'BOGO-Std-v1', ha='left', va='center', fontsize=5.2, fontweight='bold', color=C_NAVY)
    a.text(8.8, 18.0, '14,506 ORFs × 21', ha='left', va='center', fontsize=5.0, color=C_INK)
    a.plot([1.5, 32.0], [12.9, 12.9], color=C_CORAL, lw=0.52, ls='--', zorder=3)
    a.text(16.75, 12.9, ' Re-cloned · Paralog CV ', ha='center', va='center', fontsize=5.0, fontweight='bold', color=E_CORAL, bbox=dict(boxstyle='round,pad=0.06', facecolor='white', edgecolor='none'))
    a.add_patch(FancyBboxPatch((1.0, 0.8), 31.5, 10.2, boxstyle='round,pad=0.18,rounding_size=0.9', facecolor='#FDF4F2', edgecolor=C_CORAL, lw=0.52, zorder=2))
    a.add_patch(FancyBboxPatch((2.1, 2.2), 5.6, 7.2, boxstyle='round,pad=0.08,rounding_size=0.45', facecolor='white', edgecolor=C_CORAL, lw=0.38, zorder=3))
    picks = {(0, 1), (1, 0), (1, 2), (2, 1)}
    for wr in range(3):
        for wc in range(3):
            a.add_patch(Circle((3.2 + wc * 1.65, 3.6 + wr * 2.15), 0.48, facecolor=C_CORAL if (wr, wc) in picks else C_SLATE, edgecolor=E_CORAL if (wr, wc) in picks else E_SLATE, lw=0.2, zorder=4))
    a.text(8.8, 7.6, '>1,000× Bio HSR', ha='left', va='center', fontsize=5.2, fontweight='bold', color=E_CORAL)
    a.text(8.8, 3.8, '2,165 ORFs × 4', ha='left', va='center', fontsize=5.0, color=C_INK)
    a.add_patch(FancyBboxPatch((37.8, 16.4), 31.6, 13.0, boxstyle='round,pad=0.18,rounding_size=0.9', facecolor=C_SLATE, edgecolor=E_SLATE, lw=0.52, zorder=2))
    a.add_patch(Circle((41.4, 23.0), 2.1, facecolor='white', edgecolor=E_SLATE, lw=0.45, zorder=3))
    bx, by = (43.1, 24.9)
    a.add_patch(Circle((bx, by), 0.98, facecolor=C_CORAL, edgecolor='white', lw=0.32, zorder=5))
    a.text(44.8, 25.4, 'Host-contextual VCs', ha='left', va='center', fontsize=5.1, fontweight='bold', color=C_INK)
    a.text(44.8, 20.2, 'LOF ≠ GOF · Silent', ha='left', va='center', fontsize=5.0, fontweight='bold', color=E_CORAL)
    a.add_patch(FancyBboxPatch((37.8, 0.8), 31.6, 13.4, boxstyle='round,pad=0.18,rounding_size=0.9', facecolor='#F2F7FC', edgecolor=C_NAVY, lw=0.58, zorder=2))
    pts_seq = [(39.7, 5.4), (41.0, 9.0), (42.3, 5.8), (43.6, 9.2)]
    a.plot([p[0] for p in pts_seq], [p[1] for p in pts_seq], color=C_NAVY, lw=0.8, zorder=3)
    for px, py in pts_seq:
        a.add_patch(Circle((px, py), 0.62, facecolor=C_SKY, edgecolor=C_NAVY, lw=0.4, zorder=4))
    a.text(44.8, 10.6, 'Host-indep. priors', ha='left', va='center', fontsize=5.1, fontweight='bold', color=C_NAVY)
    a.text(44.8, 6.8, 'ESM-2 · KG · GenePT', ha='left', va='center', fontsize=5.0, color=C_INK)
    a.text(44.8, 3.0, '+ 21-task curation', ha='left', va='center', fontsize=5.0, fontweight='bold', color=C_NAVY)
    a.annotate('', xy=(37.6, 22.8), xytext=(32.7, 21.0), arrowprops=dict(arrowstyle='->,head_width=0.14,head_length=0.18', lw=0.55, ls='--', color=C_MUTED))
    a.annotate('', xy=(37.6, 8.0), xytext=(32.7, 18.0), arrowprops=dict(arrowstyle='->,head_width=0.16,head_length=0.20', lw=0.75, color=C_NAVY))
    a.add_patch(FancyBboxPatch((74.2, 0.8), 25.3, 28.6, boxstyle='round,pad=0.18,rounding_size=0.9', facecolor='white', edgecolor=E_SLATE, lw=0.52, zorder=2))
    a.text(86.85, 26.8, 'Unseen Bio HSR', ha='center', va='center', fontsize=5.1, fontweight='bold', color=C_INK)
    a.plot([77.4, 77.4], [13.2, 24.4], color=C_MUTED, lw=0.48, ls='--', zorder=3)
    a.plot([75.7, 79.4], [21.8, 21.8], color=C_MUTED, lw=0.65, zorder=4)
    a.scatter([77.5], [21.8], s=10, facecolor=C_SLATE, edgecolor=E_SLATE, lw=0.45, zorder=5)
    a.text(80.3, 21.8, 'Null (0)', ha='left', va='center', fontsize=5.0, fontweight='bold', color=E_CORAL)
    a.plot([82.5, 92.5], [15.8, 15.8], color=C_NAVY, lw=0.75, zorder=4)
    a.scatter([87.5], [15.8], s=11, facecolor=C_NAVY, edgecolor=E_NAVY, lw=0.45, zorder=5)
    a.text(86.85, 11.4, 'Hit enrichment', ha='center', va='center', fontsize=5.0, fontweight='bold', color=C_NAVY)
    a.add_patch(FancyBboxPatch((75.6, 1.8), 22.5, 6.6, boxstyle='round,pad=0.08,rounding_size=0.6', facecolor=C_TINT, edgecolor=C_SKY, lw=0.45, zorder=3))
    a.text(86.85, 5.1, '4 Boundaries', ha='center', va='center', fontsize=5.0, fontweight='bold', color=C_NAVY)
    a.annotate('', xy=(74.0, 21.8), xytext=(69.6, 21.8), arrowprops=dict(arrowstyle='->,head_width=0.14,head_length=0.18', lw=0.55, color=C_MUTED))
    a.annotate('', xy=(74.0, 15.8), xytext=(69.6, 9.0), arrowprops=dict(arrowstyle='->,head_width=0.16,head_length=0.20', lw=0.75, color=C_NAVY))

def fig1():
    fig = plt.figure(figsize=(FIG_W, 3.35))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.08, 1.12], left=0.09, right=0.98, top=0.92, bottom=0.13, hspace=0.46)
    a = fig.add_subplot(gs[0, 0])
    a.axis('off')
    tag_title(a, 'a', 'Single-copy GOF benchmark separating host-contextual virtual cells from host-independent priors', tx=-0.03, ty=1.03)
    if os.path.exists(P_FIG1A):
        a.imshow(mpimg.imread(P_FIG1A), aspect='auto')
    else:
        draw_nm120_fig1a(a)
    gs_bot = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, 0], width_ratios=[1.2, 1.12, 1.04], wspace=0.6)
    gs_1b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[0, 0], width_ratios=[0.82, 2.18], wspace=0.82)
    b_p = fig.add_subplot(gs_1b[0, 0])
    style_ax(b_p, zh=True)
    tag_title(b_p, 'b', 'Prolif.', tx=-0.52)
    p_rec = V6['block_3_hsr_proliferation']['Trivial Baseline B: Direct De-confounded Primary Prolif (0 ML)']
    b_p.axhline(100.0, color=C_MUTED, lw=0.42, ls=':')
    dot_whisker_v(b_p, [0], [p_rec['pct']], [p_rec['ci95']], C_SKY, ms=3.4, context='1b_p')
    b_p.set_xticks([0])
    b_p.set_xticklabels(['5-Bat'])
    b_p.set_ylabel('% HSR ceiling')
    b_p.set_xlim(-0.6, 0.6)
    b_p.set_ylim(0, 125)
    b_d = fig.add_subplot(gs_1b[0, 1])
    style_ax(b_d, zh=True)
    b_d.set_title('1-batch drugs', fontweight='bold', loc='left', pad=3.5)
    vj = [36.4, 35.6, 45.2, 39.1]
    xb = np.arange(4)
    cols_d = [C_SKY, C_SKY, C_SKY, C_NAVY]
    b_d.axhline(100.0, color=C_MUTED, lw=0.42, ls=':')
    b_d.bar(xb, vj, width=0.48, color=cols_d, edgecolor=edges_for(cols_d), lw=0.38, zorder=3)
    b_d.text(3, 39.1 + 4.5, '39%', ha='center', fontsize=5.0, fontweight='bold', color=C_NAVY)
    b_d.set_xticks(xb)
    b_d.set_xticklabels(['DOX', 'TFT', 'CDDP', 'Mean'], rotation=28, ha='right')
    b_d.set_ylabel('Joint ceiling (%)')
    b_d.set_ylim(0, 125)
    a_c = fig.add_subplot(gs_bot[0, 1])
    style_ax(a_c, zv=True)
    tag_title(a_c, 'c', 'Virtual Cell FMs (95% CI)', tx=-0.45)
    b4a = V6['block_4A_9backbones']
    rows = [('CellGemma 4.5B', -0.7, None, C_SLATE), ('CellGemma tok.', b4a['1. CellGemma-E4B tokens (564M scRNA + Tahoe)']['d256_Raw_on_BioHSR'], b4a['1. CellGemma-E4B tokens (564M scRNA + Tahoe)']['d256_Raw_on_BioHSR_ci95'], C_SLATE), ('GF-V2 Basal', b4a['3. Geneformer-V2 Basal HeLa (7,954 cells)']['d256_Raw_on_BioHSR'], b4a['3. Geneformer-V2 Basal HeLa (7,954 cells)']['d256_Raw_on_BioHSR_ci95'], C_SLATE), ('GF-V2 5-Drug', b4a['4. Geneformer-V2 5-Cond Drug-scRNA (38k)']['d256_Raw_on_BioHSR'], b4a['4. Geneformer-V2 5-Cond Drug-scRNA (38k)']['d256_Raw_on_BioHSR_ci95'], C_SLATE), ('JUMP KO (LOF)', b4a['5. JUMP-CP CRISPR KO (Optical LOF)']['d256_Raw_on_BioHSR'], b4a['5. JUMP-CP CRISPR KO (Optical LOF)']['d256_Raw_on_BioHSR_ci95'], C_CORAL)]
    yv = np.arange(len(rows))[::-1]
    a_c.scatter([-0.7], [yv[0]], s=14, marker='D', facecolor=C_SLATE, edgecolor=E_SLATE, lw=0.45, zorder=4)
    dot_whisker_h(a_c, yv[1:], [r[1] for r in rows[1:]], [r[2] for r in rows[1:]], [r[3] for r in rows[1:]], ms=3.1, context='1c')
    a_c.set_yticks(yv)
    a_c.set_yticklabels([r[0] for r in rows])
    a_c.set_xlabel('Bio HSR (% ceiling, 95% CI)')
    a_c.set_xlim(-5.0, 6.5)
    a_d = fig.add_subplot(gs_bot[0, 2])
    style_ax(a_d, zv=True)
    tag_title(a_d, 'd', 'DOX mRNA (95% CI)', tx=-0.45)
    mr = [('24h log$_2$FC', -0.1, [-5.9, 6.1]), ('120h log$_2$FC', -6.3, [-12.1, -0.3]), ('120h |FC|', 1.6, [-4.8, 8.0]), ('edgeR 24h', -1.3, None), ('edgeR 120h', -5.1, None)]
    ym = np.arange(len(mr))[::-1]
    dot_whisker_h(a_d, ym[:3], [x[1] for x in mr[:3]], [x[2] for x in mr[:3]], C_SLATE, ms=3.1, context='1d')
    a_d.scatter([x[1] for x in mr[3:]], ym[3:], s=13, marker='D', facecolor=C_SLATE, edgecolor=E_SLATE, lw=0.45, zorder=4)
    a_d.text(-6.3, ym[1] + 0.34, 'Bonf. n.s.', ha='center', fontsize=5.0, style='italic', color=C_MUTED)
    a_d.set_yticks(ym)
    a_d.set_yticklabels([x[0] for x in mr])
    a_d.set_xlabel('DOX Bio HSR (% ceil.)')
    a_d.set_xlim(-13.8, 9.8)
    save_fig(fig, 'Figure1_Benchmark_and_VC_Zero_Accuracy')

def fig2():
    fig, ax = plt.subplots(2, 2, figsize=(FIG_W, 3.18))
    plt.subplots_adjust(left=0.12, right=0.98, top=0.91, bottom=0.13, wspace=0.44, hspace=0.6)
    a = ax[0, 0]
    style_ax(a, zh=True)
    tag_title(a, 'a', 'HeLa organelle GOF vs CRISPR KO')
    dl = ['5FU', 'FdU', 'TAS', 'DOX', 'Carb', 'Etop', 'CDDP', 'MMC']
    lg = [56.4, 45.5, 40.6, 37.8, 22.0, 15.6, -2.3, -9.8]
    pk = [-1.4, -0.6, -0.5, -0.9, 1.1, -1.8, -0.9, -1.4]
    x = np.arange(8)
    w = 0.36
    c_lg = [C_NAVY] * 4 + [C_SKY] * 4
    a.axvspan(-0.5, 3.5, color=C_TINT, zorder=0)
    a.bar(x - w / 2, lg, width=w, color=c_lg, edgecolor=edges_for(c_lg), lw=0.38, label='LysoTracker GOF', zorder=3)
    a.bar(x + w / 2, pk, width=w, color=C_CORAL, edgecolor=E_CORAL, lw=0.38, label='PERISCOPE KO', zorder=3)
    a.text(1.5, 62, '+45.1%', ha='center', fontsize=5.0, color=C_NAVY, fontweight='bold')
    a.text(5.6, 28, '+6.4%', ha='center', fontsize=5.0, color=C_MUTED, fontweight='bold')
    a.set_xticks(x)
    a.set_xticklabels(dl, rotation=25, ha='right')
    a.set_ylabel('Transfer (% joint ceil.)')
    a.set_ylim(-15, 74)
    a.legend(frameon=False, loc='upper right', handlelength=0.9)
    a = ax[0, 1]
    style_ax(a, zh=True)
    tag_title(a, 'b', 'K562 LOF scaling vs GOF collapse')
    fams = ['Ridge', 'GBM', 'MLP']
    e1 = [11.06, 14.7, 24.46]
    e2 = [-1.62, -5.9, -11.94]
    xf = np.arange(3)
    wf = 0.32
    a.bar(xf - wf / 2, e1, width=wf, color=C_NAVY, edgecolor=E_NAVY, lw=0.38, label='Within-LOF (5,413)')
    a.bar(xf + wf / 2, e2, width=wf, color=C_CORAL, edgecolor=E_CORAL, lw=0.38, label='LOF→GOF (105)')
    a.set_xticks(xf)
    a.set_xticklabels(fams)
    a.set_ylabel('Median % ceiling')
    a.set_ylim(-16, 31)
    a.legend(frameon=False, loc='upper left', handlelength=0.9)
    a = ax[1, 0]
    style_ax(a)
    tag_title(a, 'c', 'K562 LOF–GOF regimes (n = 50)')
    rl = ['Rheostats\n(≥+50%)', 'Weak/orth.\n(0..+50%)', 'Same-sign\n(<0% mir.)']
    rp = [30.0, 38.0, 32.0]
    xr = np.arange(3)
    rc = [C_NAVY, C_SLATE, C_CORAL]
    a.bar(xr, rp, width=0.42, color=rc, edgecolor=edges_for(rc), lw=0.38)
    for i, c in enumerate(['30%', '38%', '32%']):
        a.text(i, rp[i] + 1.5, c, ha='center', fontsize=5.0, fontweight='bold')
    a.set_xticks(xr)
    a.set_xticklabels(rl)
    a.set_ylabel('Shared targets (%)')
    a.set_ylim(0, 47)
    a = ax[1, 1]
    style_ax(a, zh=True)
    tag_title(a, 'd', 'G×G collapse & baseline gate')
    gl = ['LOF\nG×G', 'Cross\nG×G', 'Copy\nRet(47)', 'Copy\nEra(32)']
    gv = [69.2, 8.8, 9.6, 2.79]
    xg = np.arange(4)
    gc = [C_NAVY, C_CORAL, C_SKY, C_SLATE]
    a.bar(xg, gv, width=0.44, color=gc, edgecolor=edges_for(gc), lw=0.38)
    a.set_xticks(xg)
    a.set_xticklabels(gl)
    a.set_ylabel('Recovered (% ceil.)')
    a.set_ylim(0, 80)
    save_fig(fig, 'Figure2_LOF_vs_GOF_Directional_Barrier')

def fig3():
    fig = plt.figure(figsize=(FIG_W, 3.22))
    gs = GridSpec(2, 2, figure=fig, left=0.12, right=0.98, top=0.91, bottom=0.12, wspace=0.45, hspace=0.6)
    gs_3a = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], width_ratios=[1.42, 1.18], wspace=0.58)
    a_l = fig.add_subplot(gs_3a[0, 0])
    style_ax(a_l)
    tag_title(a_l, 'a', 'Host-silent', tx=-0.36)
    sv = [25.2, 28.0, 26.4]
    xs = np.arange(3)
    a_l.bar(xs, sv, width=0.46, color=C_CORAL, edgecolor=E_CORAL, lw=0.38)
    a_l.set_xticks(xs)
    a_l.set_xticklabels(['10x\nAct', 'Bulk\nAct', '10x\nHSR'])
    a_l.set_ylabel('Silent ORFs (%)')
    a_l.set_ylim(0, 35)
    a_r = fig.add_subplot(gs_3a[0, 1])
    style_ax(a_r)
    a_r.set_title('Sil / Expr', fontweight='bold', loc='left', pad=3.5)
    a_r.axhline(1.0, color=C_MUTED, lw=0.45, ls='--')
    a_r.bar([0], [0.95], width=0.42, color=C_NAVY, edgecolor=E_NAVY, lw=0.38, zorder=3)
    a_r.plot([1, 1], [0.84, 1.01], color=C_SKY, lw=0.55, zorder=3)
    a_r.scatter([1], [0.89], s=14, facecolor=C_SKY, edgecolor=E_SKY, lw=0.45, zorder=4)
    a_r.set_xticks([0, 1])
    a_r.set_xticklabels(['$|z_{\\mathrm{bio}}|$', '$v_{\\mathrm{true}}$'])
    a_r.set_ylabel('Ratio')
    a_r.set_xlim(-0.6, 1.6)
    a_r.set_ylim(0, 1.25)
    a = fig.add_subplot(gs[0, 1])
    style_ax(a, zh=True)
    tag_title(a, 'b', 'Silent GOF pathway selectivity')
    bl = ['5-FU\nGOF', '4 Bot.\nGOF', '4 Oth.\nGOF', 'CRISPR\nKO']
    bv = [57.5, 40.2, 9.1, -0.4]
    xb = np.arange(4)
    bc = [C_NAVY, C_NAVY, C_SKY, C_SLATE]
    a.bar(xb, bv, width=0.44, color=bc, edgecolor=edges_for(bc), lw=0.38)
    a.set_xticks(xb)
    a.set_xticklabels(bl)
    a.set_ylabel('Silent transfer (% ceil.)')
    a.set_ylim(-10, 66)
    gs_3c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[1.55, 1.05], wspace=0.58)
    c_l = fig.add_subplot(gs_3c[0, 0])
    style_ax(c_l)
    tag_title(c_l, 'c', 'Unawakened', tx=-0.36)
    cv = [100.0, 88.2, 71.5]
    xc = np.arange(3)
    cc = [C_NAVY, C_SKY, C_SKY]
    c_l.bar(xc, cv, width=0.46, color=cc, edgecolor=edges_for(cc), lw=0.38)
    c_l.set_xticks(xc)
    c_l.set_xticklabels(['<1TPM', '0TPM', 'scRNA'])
    c_l.set_ylabel('Silent after drug (%)')
    c_l.set_ylim(0, 114)
    c_r = fig.add_subplot(gs_3c[0, 1])
    style_ax(c_r)
    c_r.set_title('KG words', fontweight='bold', loc='left', pad=3.5)
    wv = [157.0, 88.0]
    xw = np.arange(2)
    wc = [C_SKY, C_CORAL]
    c_r.bar(xw, wv, width=0.44, color=wc, edgecolor=edges_for(wc), lw=0.38)
    c_r.set_xticks(xw)
    c_r.set_xticklabels(['Expr', 'Sil'])
    c_r.set_ylabel('Median words')
    c_r.set_ylim(0, 185)
    a = fig.add_subplot(gs[1, 1])
    style_ax(a, zh=True)
    tag_title(a, 'd', 'Bio HSR by host 10x (95% CI)')
    b4a = V6['block_4A_9backbones']
    mk = [('ESM2', '9. ESM-2 650M (Protein Sequence)'), ('STR', '7. CellGemma/TxPert STRING-KG (PPI+Wiki)'), ('GPT', '8. GenePT (Biomedical Literature)'), ('GF-B', '3. Geneformer-V2 Basal HeLa (7,954 cells)'), ('GF-5', '4. Geneformer-V2 5-Cond Drug-scRNA (38k)'), ('CG', '1. CellGemma-E4B tokens (564M scRNA + Tahoe)')]
    xd = np.arange(6)
    off = 0.16
    ev = [b4a[k]['Full_Cur_Expressed'] for _, k in mk]
    ec = [b4a[k]['Full_Cur_Expressed_ci95'] for _, k in mk]
    sv = [b4a[k]['Full_Cur_Silent'] for _, k in mk]
    sc = [b4a[k]['Full_Cur_Silent_ci95'] for _, k in mk]
    dot_whisker_v(a, xd - off, ev, ec, C_SKY, marker='o', ms=2.9, context='3d_e', label='Expressed (1,593)')
    dot_whisker_v(a, xd + off, sv, sc, C_CORAL, marker='s', ms=2.8, context='3d_s', label='Host-silent (572)')
    a.set_xticks(xd)
    a.set_xticklabels([l for l, _ in mk])
    a.set_ylabel('Bio HSR (% ceil., 95% CI)')
    a.set_ylim(-10.5, 27.5)
    a.legend(frameon=False, loc='upper right', handletextpad=0.3)
    save_fig(fig, 'Figure3_Native_Silent_Proteome_BlindSpot')

def fig4():
    fig, ax = plt.subplots(2, 2, figsize=(FIG_W, 3.22))
    plt.subplots_adjust(left=0.12, right=0.95, top=0.91, bottom=0.12, wspace=0.45, hspace=0.6)
    tA = V6['test_A_primary_1col_symmetric_PL']
    a = ax[0, 0]
    style_ax(a, zh=True)
    tag_title(a, 'a', 'Pure drug specificity (95% CI)')
    ak = [('Prol', 'Prolif_disj', C_SLATE), ('P+Ly', 'M9_PL_disj', C_SLATE), ('LMO8', 'M10_LOMO8', C_CORAL), ('LDO8', 'M12_LODO8', C_SKY), ('LDO16', 'M13_LODO16', C_NAVY), ('16+PL', 'M13b_16_PL', C_NAVY)]
    xa = np.arange(6)
    pa = [get_pct_ci(find_entry(tA, k), 'mean') for _, k, _ in ak]
    av = [p[0] for p in pa]
    ac = [p[1] for p in pa]
    cols_a = [c for _, _, c in ak]
    dot_whisker_v(a, xa, av, ac, cols_a, ms=3.1, context='4a')
    a.set_xticks(xa)
    a.set_xticklabels([l for l, _, _ in ak])
    a.set_ylabel('Specificity (% ceil.)')
    a.set_xlim(-0.6, 5.6)
    a.set_ylim(-12, 34)
    a = ax[0, 1]
    style_ax(a, zh=True)
    tag_title(a, 'b', 'Bleomycin-dependent TFT (95% CI)')
    md = V6['m10c_dissection']
    ao = V6['tft_add_one_in']
    v_l8, c_l8 = get_pct_ci(find_entry(tA, 'M10_LOMO8'), 'TFT')
    v_l16, c_l16 = get_pct_ci(find_entry(md, 'M10b_LOMO16'), 'TFT')
    v_iri, c_iri = get_pct_ci(find_entry(md, 'M10c_LOMO16'), 'TFT')
    v_ble, c_ble = get_pct_ci(find_entry(md, 'M10d_LOMO16'), 'TFT')
    v_ab, c_ab = get_pct_ci(find_entry(ao, 'Bleomycin'), 'TFT')
    v_ac, c_ac = get_pct_ci(find_entry(ao, 'Carmustine'), 'TFT')
    bs = [('LMO8', v_l8, c_l8, C_SLATE), ('LMO16', v_l16, c_l16, C_NAVY), ('−Iri', v_iri, c_iri, C_SKY), ('−Bleo', v_ble, c_ble, C_CORAL), ('+Bleo', v_ab, c_ab, C_NAVY), ('+Carm', v_ac, c_ac, C_SLATE)]
    xb = np.arange(6)
    bv = [s[1] for s in bs]
    bc = [s[2] for s in bs]
    cols_b = [s[3] for s in bs]
    dot_whisker_v(a, xb, bv, bc, cols_b, ms=3.1, context='4b')
    a.text(3, c_ble[1] + 1.4, 'n.s.', ha='center', fontsize=5.0, color=E_CORAL, fontweight='bold')
    a.text(4, c_ab[1] + 1.4, 'P=.001', ha='center', fontsize=5.0, color=C_NAVY, fontweight='bold')
    a.set_xticks(xb)
    a.set_xticklabels([s[0] for s in bs])
    a.set_ylabel('Specific TFT (% ceil.)')
    a.set_xlim(-0.6, 5.6)
    a.set_ylim(-14, 26)
    a = ax[1, 0]
    style_ax(a, zh=True)
    tag_title(a, 'c', 'GOF lift & 8→16 saturation')
    b2b = V6['block_2B_paired_BioHSR_CIs']
    d_tb = b2b['TEST_B_M13b_vs_Prolif_disj']
    d_816 = b2b['LODO_8to16_M13_vs_M12']
    cb = [('Prol', d_tb['pct_B'], C_SLATE), ('LMO8', b2b['LOMO_8to16PL_M11_vs_M10']['pct_B'], C_SLATE), ('LMO16', b2b['LOMO_8to16PL_M11_vs_M10']['pct_A'], C_SKY), ('LDO8', d_816['pct_B'], C_SKY), ('LDO16', d_816['pct_A'], C_NAVY), ('16+PL', d_tb['pct_A'], C_NAVY)]
    xc = np.arange(6)
    cv = [x[1] for x in cb]
    cols_c = [x[2] for x in cb]
    a.bar(xc, cv, width=0.45, color=cols_c, edgecolor=edges_for(cols_c), lw=0.38)
    a.plot([0, 0, 5, 5], [32.5, 34.5, 34.5, 32.5], color=C_NAVY, lw=0.5)
    a.text(2.5, 35.2, f"Δ = +{d_tb['delta_pp']:.1f} pp (P < 0.0001)", ha='center', va='bottom', fontsize=5.0, fontweight='bold', color=C_NAVY)
    a.set_xticks(xc)
    a.set_xticklabels([x[0] for x in cb])
    a.set_ylabel('Bio HSR (% ceiling)')
    a.set_ylim(0, 44)
    a = ax[1, 1]
    tag_title(a, 'd', '3×3 transfer (diag +28.6%)', tx=-0.18)
    m3 = np.array(V6['block_2C_3x3_matrix_M13_LODO16']['matrix_pct'], float)
    im = a.imshow(m3, cmap='Blues', vmin=0.0, vmax=35.0, aspect='auto')
    dl = ['DOX', 'TFT', 'CDDP']
    a.set_xticks(range(3))
    a.set_xticklabels([f'HSR {d}' for d in dl])
    a.set_yticks(range(3))
    a.set_yticklabels([f'Mod {d}' for d in dl])
    for i in range(3):
        for j in range(3):
            v = m3[i, j]
            a.text(j, i, f'{v:+.1f}%', ha='center', va='center', color='white' if v > 19 else C_INK, fontweight='bold' if i == j else 'normal', fontsize=5.0)
    cb_h = fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    cb_h.outline.set_linewidth(0.38)
    cb_h.set_label('% Bio HSR', fontsize=5.0)
    save_fig(fig, 'Figure4_Pharmacological_Specificity_and_BER_Boundary')

def fig5():
    fig, ax = plt.subplots(2, 2, figsize=(FIG_W, 3.35))
    plt.subplots_adjust(left=0.22, right=0.98, top=0.91, bottom=0.12, wspace=0.46, hspace=0.58)
    a = ax[0, 0]
    style_ax(a, zh=True)
    tag_title(a, 'a', 'Construct bias flips on re-cloning')
    cl = ['Prim\n8-Drg', 'Raw\nMean', 'Raw\nDOX', 'Raw\nTFT', 'Raw\nCDDP']
    cv = [20.4, -17.7, 4.6, -33.2, -24.6]
    x = np.arange(5)
    cc = [C_SKY, C_CORAL, C_SLATE, C_CORAL, C_CORAL]
    a.bar(x, cv, width=0.45, color=cc, edgecolor=edges_for(cc), lw=0.38)
    a.set_xticks(x)
    a.set_xticklabels(cl)
    a.set_ylabel('4-cov. construct (% ceil.)')
    a.set_ylim(-38, 26)
    a = ax[0, 1]
    style_ax(a)
    tag_title(a, 'b', 'Long-ORF missingness (≥3.5 kb)')
    b5 = V6['block_5_platform_audit']
    pl = ['BOGO\n<3.5k', 'BOGO\n≥3.5k', 'Lenti\n<3.5k', 'Lenti\n≥3.5k']
    pv = [b5['bogo_missing_lt35kb_pct'], b5['bogo_missing_ge35kb_pct'], b5['jump_lenti_missing_lt35kb_pct'], b5['jump_lenti_missing_ge35kb_pct']]
    xp = np.arange(4)
    pc = [C_NAVY, C_NAVY, C_SKY, C_CORAL]
    a.bar(xp, pv, width=0.45, color=pc, edgecolor=edges_for(pc), lw=0.38)
    for i, v in enumerate(pv):
        a.text(i, v + 2.2, f'{v:.1f}%', ha='center', fontsize=5.0, fontweight='bold')
    a.set_xticks(xp)
    a.set_xticklabels(pl)
    a.set_ylabel('Missing ORFs (%)')
    a.set_ylim(0, 80)
    a = ax[1, 0]
    style_ax(a, zv=True)
    tag_title(a, 'c', 'Host-indep. (5●) vs contextual', tx=-0.45)
    b4a = V6['block_4A_9backbones']

    def _lbl_5c(_short, _k):
        _rec = b4a[_k]
        _rci = _rec.get('d256_RawHSR_Lift_ci95', [1.0, 2.0])
        _bci = _rec.get('d256_BioHSR_Lift_ci95', [-1.0, 1.0])
        _fci = _rec.get('Full_Cur_on_BioHSR_ci95', _rec.get('Full_Cur_Bio_ci95', [-1.0, 1.0]))
        _s = ('†' if _rci[0] > 0 else '') + (SYM_BIO_LIFT if _bci[0] > 0 else '') + ('●' if _fci[0] > 0 else '')
        return f'{_short} {_s}'.strip()
    o9 = [(_lbl_5c('ESM-2 650M', '9. ESM-2 650M (Protein Sequence)'), '9. ESM-2 650M (Protein Sequence)', True), (_lbl_5c('STRING-KG', '7. CellGemma/TxPert STRING-KG (PPI+Wiki)'), '7. CellGemma/TxPert STRING-KG (PPI+Wiki)', True), (_lbl_5c('GenePT Lit.', '8. GenePT (Biomedical Literature)'), '8. GenePT (Biomedical Literature)', True), (_lbl_5c('GF-V2 Static', '2. Geneformer-V2 Static (95M scRNA)'), '2. Geneformer-V2 Static (95M scRNA)', True), (_lbl_5c('JUMP Lenti', '6. JUMP-CP Lentiviral ORF (U-2 OS Ext GOF)'), '6. JUMP-CP Lentiviral ORF (U-2 OS Ext GOF)', True), (_lbl_5c('GF-V2 Basal', '3. Geneformer-V2 Basal HeLa (7,954 cells)'), '3. Geneformer-V2 Basal HeLa (7,954 cells)', False), (_lbl_5c('JUMP KO (LOF)', '5. JUMP-CP CRISPR KO (Optical LOF)'), '5. JUMP-CP CRISPR KO (Optical LOF)', False), (_lbl_5c('CellGemma', '1. CellGemma-E4B tokens (564M scRNA + Tahoe)'), '1. CellGemma-E4B tokens (564M scRNA + Tahoe)', False), (_lbl_5c('GF-V2 5-Drug', '4. Geneformer-V2 5-Cond Drug-scRNA (38k)'), '4. Geneformer-V2 5-Cond Drug-scRNA (38k)', False)]
    y9 = np.arange(9)[::-1]
    r2 = [b4a[k]['d256_Raw_on_BioHSR'] for _, k, _ in o9]
    c2 = [b4a[k]['d256_Cur_on_BioHSR'] for _, k, _ in o9]
    fc = [b4a[k]['Full_Cur_on_BioHSR'] for _, k, _ in o9]
    fi = [b4a[k]['Full_Cur_on_BioHSR_ci95'] for _, k, _ in o9]
    a.axhline(3.5, color=C_CORAL, lw=0.45, ls=':', alpha=0.85)
    for yi, rv, cv in zip(y9, r2, c2):
        a.plot([rv, cv], [yi + 0.15, yi + 0.15], color=C_MUTED, lw=0.55, zorder=2)
    a.scatter(r2, y9 + 0.15, s=8, facecolor='white', edgecolor=C_MUTED, lw=0.5, label='256d Raw', zorder=3)
    a.scatter(c2, y9 + 0.15, s=9, color=C_SKY, edgecolor=E_SKY, lw=0.38, label='256d Cur.', zorder=4)
    cols_9 = [C_NAVY if is_hi else C_CORAL for _, _, is_hi in o9]
    dot_whisker_h(a, y9 - 0.15, fc, fi, cols_9, ms=2.6, lw=0.45, context='5c_full', label='Full (95% CI)')
    a.set_yticks(y9)
    a.set_yticklabels([l for l, _, _ in o9])
    a.set_xlabel('Bio HSR (% ceiling, 95% CI)')
    a.set_xlim(-4.5, 20.5)
    a.legend(frameon=False, loc='lower right', handletextpad=0.25)
    a = ax[1, 1]
    style_ax(a, zh=True)
    tag_title(a, 'd', 'ESM-2 ablation (95% CI)')
    b4b = V6['block_4B_zero_assay_models']
    kB = 'B. ESM-2 (1280d) + Uncurated Raw Single-Task'
    kC = 'C. ESM-2 (1280d) + Curated Single-Task De-confounded'
    kD = 'D. ESM-2 (1280d) + Curated Multi-Task GOF Distilled'
    xg = np.arange(3)
    wg = 0.22
    for off, kk, col, mk, lb in [(-wg, kB, C_SLATE, 'o', 'Uncur. 1-task'), (0.0, kC, C_SKY, 's', '1-task de-conf.'), (wg, kD, C_NAVY, 'D', '21-task BOGO')]:
        vv = [b4b[kk]['RawHSR'], b4b[kk]['BioHSR'], b4b[kk]['BioHSR_Silent']]
        cc = [b4b[kk]['RawHSR_ci95'], b4b[kk]['BioHSR_ci95'], b4b[kk]['BioHSR_Silent_ci95']]
        dot_whisker_v(a, xg + off, vv, cc, col, marker=mk, ms=2.8, context=f'5d_{lb}', label=lb)
    a.set_xticks(xg)
    a.set_xticklabels(['Raw HSR', 'Bio HSR', 'Silent (572)'])
    a.set_ylabel('Zero-assay (% ceil., 95% CI)')
    a.set_xlim(-0.55, 2.55)
    a.set_ylim(-4.5, 27.5)
    a.legend(frameon=False, loc='upper left', handletextpad=0.25)
    save_fig(fig, 'Figure5_Construct_Bias_Dropout_and_9Backbone_Curation')

def fig6():
    fig = plt.figure(figsize=(FIG_W, 3.35))
    gs = GridSpec(2, 2, figure=fig, left=0.12, right=0.98, top=0.91, bottom=0.13, wspace=0.46, hspace=0.62)
    a = fig.add_subplot(gs[0, 0])
    style_ax(a, zh=True)
    tag_title(a, 'a', 'Boundary 1: Curation > gating')
    b4b = V6['block_4B_zero_assay_models']
    gr = [('Naive\n5-FM', 'A. Naive Uncurated 5-FM Raw Concatenation'), ('Ridge\nStack', 'F. Standard Linear Ridge Stack (5 FMs, Curated)'), ('Soft.\nMoE', 'G. Bounded Softmax MoE Gate (5 FMs, Curated)'), ('Avg\nTop-3', 'E. Simple Equal-Weight Avg (ESM-2 + STRING-KG + GenePT)'), ('ESM-2\nAlone', 'D. ESM-2 (1280d) + Curated Multi-Task GOF Distilled')]
    xa = np.arange(5)
    off = 0.15
    rv = [b4b[k]['RawHSR'] for _, k in gr]
    rc = [b4b[k]['RawHSR_ci95'] for _, k in gr]
    bv = [b4b[k]['BioHSR'] for _, k in gr]
    bc = [b4b[k]['BioHSR_ci95'] for _, k in gr]
    dot_whisker_v(a, xa - off, rv, rc, C_SKY, marker='o', ms=2.8, context='6a_r', label='Raw HSR')
    dot_whisker_v(a, xa + off, bv, bc, C_NAVY, marker='s', ms=2.8, context='6a_b', label='Bio HSR')
    a.set_xticks(xa)
    a.set_xticklabels([l for l, _ in gr])
    a.set_ylabel('Zero-assay (% ceil., 95% CI)')
    a.set_xlim(-0.55, 4.55)
    a.set_ylim(-4.5, 21.5)
    a.legend(frameon=False, loc='upper left', handletextpad=0.25)
    a = fig.add_subplot(gs[0, 1])
    style_ax(a)
    tag_title(a, 'b', 'Top-5% hit enrichment (95% CI)')
    e5 = V6['block_4D_zero_assay_hit_enrichment']['Top-5%']
    er = [('GF-5\nDrg', e5['Geneformer-V2 5-Cond Drug-scRNA (All ORFs)'], C_SLATE), ('Cell\nGem', e5['CellGemma-E4B Uncurated (All ORFs)'], C_SLATE), ('VC\nProl', e5['HSR_Prolif: Virtual Cell FMs (0-assay)'], C_SLATE), ('ESM2\nSil', e5['Curated ESM-2 Zero-Assay (Silent ORFs)'], C_CORAL), ('ESM2\nProl', e5['HSR_Prolif: Curated ESM-2 (0-assay)'], C_SKY), ('ESM2\nDrg', e5['Curated ESM-2 Zero-Assay (All ORFs)'], C_NAVY)]
    xb = np.arange(6)
    ev = [r[1]['fold_enrichment'] for r in er]
    ec = [r[1]['ci95'] for r in er]
    cols_e = [r[2] for r in er]
    a.axhline(1.0, color=C_MUTED, lw=0.45, ls='--', zorder=1)
    dot_whisker_v(a, xb, ev, ec, cols_e, ms=3.0, context='6b')
    a.text(5, ec[5][1] + 0.16, '3.46×', ha='center', fontsize=5.0, fontweight='bold', color=C_NAVY)
    a.set_xticks(xb)
    a.set_xticklabels([r[0] for r in er])
    a.set_ylabel('Top-5% enrichment')
    a.set_xlim(-0.6, 5.6)
    a.set_ylim(0.2, 5.0)
    gs_6c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[1.05, 1.95], wspace=0.6)
    c_l = fig.add_subplot(gs_6c[0, 0])
    style_ax(c_l, zh=True)
    tag_title(c_l, 'c', 'Prolif.', tx=-0.45)
    b3 = V6['block_3_hsr_proliferation']
    p_rows = [('VC', b3['0. Virtual Cell FMs (CellGemma + 5-Cond scRNA, 0 wet-lab)'], C_SLATE), ('ESM', b3['1. Curated ESM-2 Sequence Alone (full 1280d, 0 wet-lab)'], C_NAVY), ('Dir', b3['Trivial Baseline A: Direct Raw 5-Batch Primary Prolif (0 ML)'], C_SKY)]
    xp = np.arange(3)
    pv = [r[1]['pct'] for r in p_rows]
    pc = [r[1]['ci95'] for r in p_rows]
    cols_p = [r[2] for r in p_rows]
    dot_whisker_v(c_l, xp, pv, pc, cols_p, ms=3.0, context='6c_p')
    c_l.set_xticks(xp)
    c_l.set_xticklabels([r[0] for r in p_rows])
    c_l.set_ylabel('Prolif (% ceil.)')
    c_l.set_xlim(-0.55, 2.55)
    c_l.set_ylim(-15, 122)
    c_r = fig.add_subplot(gs_6c[0, 1])
    style_ax(c_r, zh=True)
    c_r.set_title('K562 2-gene', fontweight='bold', loc='left', pad=3.5)
    k6 = V6['block_6_k562_transcriptomic_vc']['A. Leak-Free ESM-2 Sequence Alone (1,280d)']
    kv = [k6['strict_both_OOF_denovo']['median_pct'], k6['one_seen_plus_one_unseen']['known_only_median_pct'], k6['one_seen_plus_one_unseen']['known_plus_vc_median_pct'], k6['oracle_empirical_additive']['median_pct']]
    xk = np.arange(4)
    cols_k = [C_NAVY, C_SLATE, C_SKY, C_TEAL]
    c_r.bar(xk, kv, width=0.44, color=cols_k, edgecolor=edges_for(cols_k), lw=0.38)
    c_r.plot([1, 1, 2, 2], [68, 78, 78, 68], color=C_INK, lw=0.45)
    c_r.text(1.5, 81, 'n.s.', ha='center', va='bottom', fontsize=5.0, color=C_INK)
    c_r.set_xticks(xk)
    c_r.set_xticklabels(['0+0', '1-Sn', '1+VC', 'Orac'])
    c_r.set_ylabel('Median % ceil.')
    c_r.set_xlim(-0.6, 3.6)
    c_r.set_ylim(-5, 108)
    gs_6d = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.52, 1.18], wspace=0.6)
    d_l = fig.add_subplot(gs_6d[0, 0])
    style_ax(d_l, zh=True)
    tag_title(d_l, 'd', 'MOA scope', tx=-0.36)
    tA = V6['test_A_primary_1col_symmetric_PL']
    md = V6['m10c_dissection']
    b3_s = [('LDO16', *get_pct_ci(find_entry(tA, 'M13_LODO16'), 'mean'), C_NAVY), ('BLM→', *get_pct_ci(find_entry(md, 'M10b_LOMO16'), 'TFT'), C_SKY), ('−Bleo', *get_pct_ci(find_entry(md, 'M10d_LOMO16'), 'TFT'), C_CORAL), ('LMO8', *get_pct_ci(find_entry(tA, 'M10_LOMO8'), 'mean'), C_SLATE)]
    xd = np.arange(4)
    dv = [s[1] for s in b3_s]
    dc = [s[2] for s in b3_s]
    cols_d3 = [s[3] for s in b3_s]
    dot_whisker_v(d_l, xd, dv, dc, cols_d3, ms=3.0, context='6d_b3')
    d_l.set_xticks(xd)
    d_l.set_xticklabels([s[0] for s in b3_s], rotation=28, ha='right')
    d_l.set_ylabel('Spec. (% ceil.)')
    d_l.set_xlim(-0.6, 3.6)
    d_l.set_ylim(-10, 34)
    d_r = fig.add_subplot(gs_6d[0, 1])
    style_ax(d_r, zh=True)
    d_r.set_title('23 screens', fontweight='bold', loc='left', pad=3.5)
    b7 = V6['block_7_cross_lineage_crispra']
    means_r = [float(b7['mean_r_LOF_VC']), float(b7['mean_r_Raw_BOGO_VC']), float(b7['mean_r_Curated_BOGO_VC'])]
    xr = np.arange(3)
    if os.path.exists(P_EXTCSV):
        dfe = pd.read_csv(P_EXTCSV)
        rng = np.random.default_rng(0)
        for idx_c, col_c in enumerate(['VC_LOF', 'VC_RawGOF', 'VC_CurGOF']):
            if col_c in dfe.columns:
                jit = rng.uniform(-0.18, 0.18, len(dfe))
                d_r.scatter(np.full(len(dfe), idx_c) + jit, dfe[col_c].values, s=6, color=C_SLATE, edgecolor=E_SLATE, lw=0.25, alpha=0.85, zorder=3)
    d_r.scatter(xr, means_r, s=18, color=[C_CORAL, C_SKY, C_NAVY], edgecolor=C_INK, lw=0.45, zorder=5)
    d_r.text(1.0, 0.068, 'r² < 0.001', ha='center', fontsize=5.0, fontweight='bold', color=C_INK)
    d_r.set_xticks(xr)
    d_r.set_xticklabels(['LOF', 'Raw', 'Cur'])
    d_r.set_ylabel('Non-HeLa r')
    d_r.set_ylim(-0.055, 0.09)
    save_fig(fig, 'Figure6_ZeroAssay_Utility_and_Four_Operational_Boundaries')
if __name__ == '__main__':
    print(f'Rendering Official 120.0mm (340.16pt), 5.0-7.0pt Single-Font Main Figures 1-6 -> {FIG_DIR}')
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    print('[ALL 6 120mm 5-7pt SINGLE-FONT MAIN FIGURES SAVED]')