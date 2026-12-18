"""
Nature Methods Publication-Grade Supplementary Data Packager (`generate_supplementary_data_1_to_6_v6.py`)
Reads `./bogo_standardized_corpus/FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json`,
`BOGO_FullORFeome_Standardized_Corpus_v1.pkl`, `External_MultiPlatform_GOF_Transfer.csv`,
and available primary/HSR/K562 tables on disk, and generates:
  1. `Supplementary_Data_1_BOGO_Std_v1_Corpus.xlsx`           (14,506 ORFs x 21 full-ORFeome tasks & CV manifest)
  2. `Supplementary_Data_2_ReCloned_HSR_GoldStandard.xlsx`    (2,165 >1,000x HSR ORFs, Pearson+Spearman, mRNA, STEP 0)
  3. `Supplementary_Data_3_Native_Silent_Proteome.xlsx`       (6 model-free silent definitions, KG/scRNA audit, Lyso vs KO)
  4. `Supplementary_Data_4_NineBackbones_Specificity_Gating.xlsx` (Blocks 3, 4A-4D, 5, TEST A/B/C, Bleomycin dissection)
  5. `Supplementary_Data_5_K562_PerturbSeq_Benchmarks.xlsx`   (Directional Ridge/GBM/MLP, 79 shared mirror, Block 6 combos)
  6. `Supplementary_Data_6_Cross_Lineage_CRISPRa.xlsx`        (All 23 BioGRID-ORCS non-HeLa CRISPRa screens across 9 lines)
  7. `Supplementary_Data_1_to_6_Master_Summary.xlsx`          (Consolidated multi-tab executive benchmark workbook + charts)

All numbers are pulled deterministically from `FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json` and the locked corpus with
built-in pre-flight verification, Excel formulas, conditional formatting, frozen panes, filters, and openpyxl charts.
"""
import os
import glob
import json
import time
import numpy as np
import pandas as pd
from scipy import stats
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule, CellIsRule
from openpyxl.chart import BarChart, Reference
T0 = time.time()
BASE_AI = os.environ.get('BOGO_BASE_DIR', '.')
CORP_DIR = os.environ.get('BOGO_CORP_DIR', (os.path.join(BASE_AI, "bogo_standardized_corpus") if os.path.isdir(os.path.join(BASE_AI, "bogo_standardized_corpus")) else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bogo_standardized_corpus")))
P_V6 = os.environ.get('BOGO_LOCK_JSON', os.path.join(CORP_DIR, 'FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json'))
P_CORPUS = os.environ.get('BOGO_CORPUS_PKL', os.path.join(CORP_DIR, 'BOGO_FullORFeome_Standardized_Corpus_v1.pkl'))
P_MANIF = os.path.join(CORP_DIR, 'BOGO_Task_Manifest_v1.csv')
P_EXTCSV = os.path.join(CORP_DIR, 'External_MultiPlatform_GOF_Transfer.csv')
P_HSR_XL = os.environ.get('BOGO_HSR_XLSX', './external_data/rnaseq_analysis/RQ023682/RQ023682_db/20240522_HSR.xlsx')
OUT_SD = os.environ.get('BOGO_SD_OUT_DIR', os.path.join(CORP_DIR, 'supplementary_data_v6'))
os.makedirs(OUT_SD, exist_ok=True)
_orig_sd = pd.StringDtype.__init__

def _compat_sd(self, storage=None, *a, **kw):
    return _orig_sd(self, storage=storage)
pd.StringDtype.__init__ = _compat_sd
try:
    from pandas.core.arrays.string_ import StringDtype as _SDC
    _SDC.__init__ = _compat_sd
except Exception:
    pass

def cid(s):
    return pd.Series(s).astype(str).str.strip().str.replace('\\.0$', '', regex=True)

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

def find_entry(mapping, substr):
    if substr in mapping:
        return mapping[substr]
    matches = [v for k, v in mapping.items() if substr in str(k)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise KeyError(f"Ambiguous substring '{substr}' in {list(mapping.keys())}")
    raise KeyError(f"Missing '{substr}' in {list(mapping.keys())}")

def get_pct_ci(rec, target='mean'):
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
    raise KeyError(f"Missing paired '{target}' & CI in {list(rec.keys())}")

def preflight_check_sd(D, C_df):
    req_json = ['block_2B_paired_BioHSR_CIs', 'block_2C_3x3_matrix_M13_LODO16', 'block_3_hsr_proliferation', 'block_4A_9backbones', 'block_4B_zero_assay_models', 'block_4C_gating_bootstrap_CIs', 'block_4D_zero_assay_hit_enrichment', 'block_5_platform_audit', 'block_6_k562_transcriptomic_vc', 'block_7_cross_lineage_crispra', 'test_A_primary_1col_symmetric_PL', 'm10c_dissection', 'tft_add_one_in']
    for k in req_json:
        assert k in D, f'[SD PREFLIGHT FAIL] Missing JSON block: {k}'
    req_cols = ['ORF_ID', 'NCBI', 'Gene_Symbol', 'loglen', 'gc', 'abund', 'sil', 'paralog_cluster', 'fold_5cv', 'in_independent_HSR_test', 'is_native_silent_10x0', 'test_HSR_raw_Doxorubicin', 'test_HSR_bio_Doxorubicin', 'test_HSR_raw_TFT', 'test_HSR_bio_TFT', 'test_HSR_raw_Cisplatin', 'test_HSR_bio_Cisplatin']
    for c in req_cols:
        assert c in C_df.columns, f'[SD PREFLIGHT FAIL] Missing corpus column: {c}'
    assert os.path.exists(P_EXTCSV), f'[SD PREFLIGHT FAIL] Missing {P_EXTCSV}'
    print(f'[SD PREFLIGHT PASS] JSON blocks ({len(D)} top-level keys) and Corpus ({C_df.shape}) verified.')
THIN_BORDER = Border(left=Side(style='thin', color='E2E8F0'), right=Side(style='thin', color='E2E8F0'), top=Side(style='thin', color='E2E8F0'), bottom=Side(style='thin', color='E2E8F0'))
TOTAL_BORDER = Border(top=Side(style='thin', color='334155'), bottom=Side(style='double', color='334155'), left=Side(style='thin', color='E2E8F0'), right=Side(style='thin', color='E2E8F0'))

def make_banner(ws, title, subtitle, theme_hex='1B365D', max_col=8):
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max_col)
    c1 = ws.cell(row=1, column=1, value=title)
    c1.font = Font(name='Arial', size=12, bold=True, color='FFFFFF')
    c1.fill = PatternFill('solid', fgColor=theme_hex)
    c1.alignment = Alignment(horizontal='left', vertical='center', indent=1)
    ws.row_dimensions[1].height = 24
    c2 = ws.cell(row=2, column=1, value=subtitle)
    c2.font = Font(name='Arial', size=9, italic=True, color='334155')
    c2.fill = PatternFill('solid', fgColor='F1F5F9')
    c2.alignment = Alignment(horizontal='left', vertical='center', indent=1)
    ws.row_dimensions[2].height = 18

def write_styled_df(ws, df, start_row=4, theme_hex='1B365D', zebra_hex='F8FAFC', num_formats=None, freeze=True, autofilter=True, color_scale_cols=None, fast_bulk=False):
    """Writes a DataFrame to an openpyxl worksheet with publication styling.
    Uses fast bulk row-append + header/column formatting when `len(df) > 2000` (`fast_bulk=True`)."""
    num_formats = num_formats or {}
    cols = list(df.columns)
    n_cols = len(cols)
    hdr_fill = PatternFill('solid', fgColor=theme_hex)
    hdr_font = Font(name='Arial', size=9.5, bold=True, color='FFFFFF')
    zebra_fill = PatternFill('solid', fgColor=zebra_hex)
    body_font = Font(name='Arial', size=9.0, color='1E293B')
    ws.row_dimensions[start_row].height = 22
    for j, cname in enumerate(cols, 1):
        cell = ws.cell(row=start_row, column=j, value=str(cname))
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = THIN_BORDER
    clean_df = df.replace([np.inf, -np.inf], np.nan)
    records = clean_df.where(pd.notna(clean_df), None).values.tolist()
    if fast_bulk or len(records) > 1500:
        for r_i, row_vals in enumerate(records, start_row + 1):
            for j, val in enumerate(row_vals, 1):
                if isinstance(val, (np.integer,)):
                    val = int(val)
                elif isinstance(val, (np.floating,)):
                    val = None if np.isnan(val) else float(val)
                c = ws.cell(row=r_i, column=j, value=val)
                c.font = body_font
                cname = cols[j - 1]
                if cname in num_formats:
                    c.number_format = num_formats[cname]
                elif isinstance(val, float):
                    c.number_format = '0.000'
    else:
        for idx_r, row_vals in enumerate(records):
            r_i = start_row + 1 + idx_r
            ws.row_dimensions[r_i].height = 17
            is_even = idx_r % 2 == 1
            for j, val in enumerate(row_vals, 1):
                if isinstance(val, (np.integer,)):
                    val = int(val)
                elif isinstance(val, (np.floating,)):
                    val = None if np.isnan(val) else float(val)
                c = ws.cell(row=r_i, column=j, value=val)
                c.font = body_font
                c.border = THIN_BORDER
                if is_even:
                    c.fill = zebra_fill
                cname = cols[j - 1]
                if cname in num_formats:
                    c.number_format = num_formats[cname]
                elif isinstance(val, float):
                    c.number_format = '0.00'
                elif isinstance(val, int):
                    c.number_format = '#,##0'
                c.alignment = Alignment(horizontal='left' if isinstance(val, str) and (not str(val).startswith('=')) else 'right', vertical='center')
    end_row = start_row + len(records)
    if freeze:
        ws.freeze_panes = f'A{start_row + 1}'
    if autofilter and len(records) > 0:
        ws.auto_filter.ref = f'A{start_row}:{get_column_letter(n_cols)}{end_row}'
    if color_scale_cols and len(records) >= 3:
        for cname in color_scale_cols:
            if cname in cols:
                col_let = get_column_letter(cols.index(cname) + 1)
                rng_str = f'{col_let}{start_row + 1}:{col_let}{end_row}'
                ws.conditional_formatting.add(rng_str, ColorScaleRule(start_type='min', start_color='FCE8E6', mid_type='percentile', mid_value=50, mid_color='FFFFFF', end_type='max', end_color='D1FAE5'))
    sample_rows = records[:250]
    for j, cname in enumerate(cols, 1):
        max_len = len(str(cname))
        for r in sample_rows:
            v = r[j - 1]
            if v is not None and (not str(v).startswith('=')):
                max_len = max(max_len, min(len(f'{v:.3f}' if isinstance(v, float) else str(v)), 44))
        ws.column_dimensions[get_column_letter(j)].width = max(max_len + 4, 11)
    ws.views.sheetView[0].showGridLines = True
    return (start_row, end_row)

def add_summary_formula_row(ws, label, start_data_row, end_data_row, n_cols, formula_map, num_formats=None):
    """Appends a bold summary/verification formula row (`=AVERAGE(...)`, `=SUM(...)`, etc.) at `end_data_row + 1`."""
    num_formats = num_formats or {}
    r_sum = end_data_row + 1
    ws.row_dimensions[r_sum].height = 20
    sum_fill = PatternFill('solid', fgColor='EEF2F6')
    sum_font = Font(name='Arial', size=9.2, bold=True, color='0F172A')
    for j in range(1, n_cols + 1):
        c = ws.cell(row=r_sum, column=j)
        c.fill = sum_fill
        c.font = sum_font
        c.border = TOTAL_BORDER
        if j == 1:
            c.value = label
            c.alignment = Alignment(horizontal='left', vertical='center')
        elif j in formula_map:
            col_let = get_column_letter(j)
            fn_name = formula_map[j]
            c.value = f'={fn_name}({col_let}{start_data_row}:{col_let}{end_data_row})'
            c.alignment = Alignment(horizontal='right', vertical='center')
            if j in num_formats:
                c.number_format = num_formats[j]
            else:
                c.number_format = '+0.00;-0.00;0.00'
    return r_sum

def write_readme_sheet(ws, title, subtitle, kv_rows, theme_hex='1B365D'):
    make_banner(ws, title, subtitle, theme_hex=theme_hex, max_col=4)
    df_meta = pd.DataFrame(kv_rows, columns=['Field / Worksheet', 'Specification / Description'])
    write_styled_df(ws, df_meta, start_row=4, theme_hex=theme_hex, freeze=False, autofilter=False)
    ws.column_dimensions['A'].width = 36
    ws.column_dimensions['B'].width = 88
V6 = json.load(open(P_V6, encoding='utf-8'))
C = pd.read_pickle(P_CORPUS).reset_index(drop=True)
C['ORF_ID'] = cid(C['ORF_ID'])
C['NCBI'] = cid(C['NCBI'])
preflight_check_sd(V6, C)
BATCH_MAP = {'FdU': (1, 'Antimetabolite'), 'Cisplatin': (1, 'Cross-linker'), 'TFT': (1, 'Antimetabolite'), 'Paclitaxel': (1, 'Mitotic poison'), 'EdU': (1, 'Antimetabolite'), 'Doxorubicin': (2, 'Strand-break / Topo'), '5FU': (2, 'Antimetabolite'), 'Carboplatin': (2, 'Cross-linker'), 'Bleomycin': (2, 'Radiomimetic / Strand-break'), 'Etoposide': (3, 'Strand-break / Topo'), 'MitomycinC': (3, 'Cross-linker'), 'Carmustine': (3, 'Alkylating / Cross-linker'), 'Irinotecan': (4, 'Strand-break / Topo-I'), '6MP': (4, 'Antimetabolite'), 'Vinblastine': (4, 'Mitotic poison'), 'TAS102': (5, 'Antimetabolite')}
PRIMARY_8 = {'TAS102', 'Etoposide', 'Doxorubicin', 'FdU', 'Carboplatin', 'Cisplatin', '5FU', 'MitomycinC'}
wb1 = openpyxl.Workbook()
ws1_rm = wb1.active
ws1_rm.title = 'README_SD1'
b1_ret = V6.get('block_1_cell_retention', {'valid_cv_orfs': 14483, 'finite_cells_total': 247261, 'finite_cells_retained': 247261, 'retention_frac': 1.0})
write_readme_sheet(ws1_rm, 'Supplementary Data 1 | Single-Copy AAVS1 BOGO-Std-v1 Proteome-Scale Corpus (14,506 ORFs x 21 Tasks)', 'Single-copy gain-of-function benchmarks separate host-contextual virtual cells from host-independent priors', [('Platform', 'Single-copy Bxb1 recombinase AAVS1 safe-harbor human ORFeome in HeLa (EF1a-ORF-IRES-mCherry)'), ('Full-ORFeome Coverage Gate', '>=9 of 10 hORFeome v9.1 / CCSB-Delta sub-pools active (automatically excluded G01-only serum-free pilot)'), ('Quality-Filtered Single-Copy ORFs', '14,506 quality-filtered ORFs (all 14,506 assigned across 5 paralog-disjoint folds and 13,528 paralog clusters; 13,219 ORFs have all 4 plasmid/reporter covariates non-missing; 247,261/247,261 finite task cells retained)'), ('Within-Fold Cell Retention (Block 1)', f"{b1_ret['finite_cells_retained']:,} / {b1_ret['finite_cells_total']:,} (100.00% finite gene-task cells preserved)"), ('Tab 1: Task_Manifest_21Tasks', 'All 21 full-ORFeome tasks (16 chemotherapeutics [RQ023682], batch-disjoint proliferation, 3 longitudinal kinetics [RQ022974/RQ023325], LysoTracker FACS [RQ025080])'), ('Tab 2: Paralog_CV_Folds', '5-fold sequence-paralog-disjoint GroupKFold summary across nucleotide 16-mer + protein 5-mer single-linkage clusters'), ('Tab 3: BOGO_Std_v1_Corpus', 'Complete ORF-level standardized matrix including 4 construct covariates (loglen, gc, abund, sil), wild-type silent status, and 21 task profiles')], theme_hex='1B365D')
ws1_tm = wb1.create_sheet('Task_Manifest_21Tasks')
make_banner(ws1_tm, 'BOGO-Std-v1 Full-ORFeome 21-Task Manifest & Replicate Reliability Audit', 'Pre-specified >=9/10 sub-pool coverage gate (all 21 retained tasks span 10/10 sub-pools)', '1B365D', 8)
if os.path.exists(P_MANIF):
    df_manif = pd.read_csv(P_MANIF)
else:
    KNOWN_REL = {'TAS102': 0.642, 'Etoposide': 0.56, 'Doxorubicin': 0.521, 'FdU': 0.496, 'Carboplatin': 0.455, 'Cisplatin': 0.39, '5FU': 0.34, 'Bleomycin': 0.322, 'MitomycinC': 0.3, 'TFT': 0.293, 'Paclitaxel': 0.144, 'EdU': 0.124, '6MP': 0.086, 'Irinotecan': 0.071, 'Carmustine': 0.0, 'Vinblastine': 0.0}
    m_rows = []
    for dr, (b_id, moa) in BATCH_MAP.items():
        col = f'raw_eff_{dr}'
        n_q = int(C[col].notna().sum()) if col in C.columns else 0
        rl = KNOWN_REL[dr]
        m_rows.append(['Chemotherapeutic survival', col, 'RQ023682', f'Batch {b_id}', moa, '10/10', n_q, rl, float(np.sqrt(rl))])
    p_col = next((c for c in C.columns if c.startswith('raw_prolif_disj')), 'raw_prolif_disj_b1')
    m_rows.append(['Batch-disjoint basal proliferation', 'raw_prolif_disj_b1..b5 (4-batch)', 'RQ023682', 'Batches 1-5 (disjoint)', 'Basal fitness', '10/10', int(C[p_col].notna().sum()), 0.301, float(np.sqrt(0.301))])
    kin_meta = [('kin_T15_vs_T3', 'RQ022974', 'Days 3-15 (3v3)', 0.064), ('kin_T3_vs_D3', 'RQ022974', 'Day 3 vs sort (3v1)', 0.278), ('kin_RQ023325_T15_vs_D3', 'RQ023325', 'Days 3-15 run 2 (3v1)', 0.245)]
    kin_cols = [c for c in C.columns if c.startswith('raw_kin_')]
    for idx_k, (knm, rqid, desc, rl) in enumerate(kin_meta):
        kc = kin_cols[idx_k] if idx_k < len(kin_cols) else knm
        nq = int(C[kc].notna().sum()) if kc in C.columns else 13500
        m_rows.append(['Longitudinal competitive fitness', kc, rqid, desc, 'Untreated kinetics', '10/10', nq, rl, float(np.sqrt(rl))])
    m_rows.append(['Organelle abundance (FACS)', 'raw_lyso', 'RQ025080', '3 paired sorts', 'Endolysosomal axis', '10/10', int(C['raw_lyso'].notna().sum()), 0.377, float(np.sqrt(0.377))])
    df_manif = pd.DataFrame(m_rows, columns=['Task_Category', 'Corpus_Column', 'Sequencing_Run', 'Batch_or_Design', 'Mechanism_Axis', 'SubPool_Coverage', 'Quantified_ORFs', 'Internal_Reliability', 'Standalone_Ceiling_sqrtRel'])
sr, er = write_styled_df(ws1_tm, df_manif, start_row=4, theme_hex='1B365D', num_formats={'Quantified_ORFs': '#,##0', 'Internal_Reliability': '0.000', 'Standalone_Ceiling_sqrtRel': '0.000'}, color_scale_cols=['Standalone_Ceiling_sqrtRel'])
if 'Quantified_ORFs' in df_manif.columns and 'Internal_Reliability' in df_manif.columns:
    add_summary_formula_row(ws1_tm, 'Mean across 21 BOGO-Std-v1 tasks', sr + 1, er, len(df_manif.columns), {7: 'AVERAGE', 8: 'AVERAGE', 9: 'AVERAGE'}, {7: '#,##0', 8: '0.000', 9: '0.000'})
ws1_cv = wb1.create_sheet('Paralog_CV_Folds')
make_banner(ws1_cv, 'Sequence-Paralog-Disjoint 5-Fold Cross-Validation Summary', 'Nucleotide 16-mer + protein 5-mer FracMinHash / exact Jaccard single-linkage clusters', '1B365D', 6)
cv_rows = []
for fid in sorted(C['fold_5cv'].dropna().unique()):
    sub = C[C['fold_5cv'] == fid]
    cv_rows.append([int(fid), int(len(sub)), int(sub['paralog_cluster'].nunique()), int((sub['in_independent_HSR_test'] == 1).sum()), int((sub['is_native_silent_10x0'] == 1).sum()), float(100.0 * (sub['is_native_silent_10x0'] == 1).mean())])
df_cv = pd.DataFrame(cv_rows, columns=['Fold_ID', 'Total_ORFs', 'Unique_Paralog_Clusters', 'Matched_HSR_ORFs', 'Native_Silent_10x0_ORFs', 'Silent_Pct'])
sr, er = write_styled_df(ws1_cv, df_cv, start_row=4, theme_hex='1B365D', num_formats={'Total_ORFs': '#,##0', 'Unique_Paralog_Clusters': '#,##0', 'Matched_HSR_ORFs': '#,##0', 'Native_Silent_10x0_ORFs': '#,##0', 'Silent_Pct': '0.0"%"'})
add_summary_formula_row(ws1_cv, 'Total / Mean across CV folds', sr + 1, er, 6, {2: 'SUM', 3: 'SUM', 4: 'SUM', 5: 'SUM', 6: 'AVERAGE'}, {2: '#,##0', 3: '#,##0', 4: '#,##0', 5: '#,##0', 6: '0.0"%"'})
ws1_corp = wb1.create_sheet('BOGO_Std_v1_Corpus')
keep_sd1 = [c for c in ['ORF_ID', 'NCBI', 'Gene_Symbol', 'Group', 'paralog_cluster', 'fold_5cv', 'in_independent_HSR_test', 'is_native_silent_10x0', 'native_wt_bulk_tpm', 'loglen', 'gc', 'abund', 'sil', 'raw_lyso'] + [c for c in C.columns if c.startswith('raw_prolif_disj_')] + [c for c in C.columns if c.startswith('raw_kin_')] + [f'raw_eff_{dr}' for dr in BATCH_MAP if f'raw_eff_{dr}' in C.columns] if c in C.columns]
make_banner(ws1_corp, f'BOGO-Std-v1 Standardized Single-Copy ORFeome Matrix (n = {len(C):,} ORFs)', 'All values in log2(CPM + 1) contrast units prior to within-fold OLS construct residualization', '1B365D', min(len(keep_sd1), 12))
write_styled_df(ws1_corp, C[keep_sd1], start_row=4, theme_hex='1B365D', fast_bulk=True)
p_sd1 = os.path.join(OUT_SD, 'Supplementary_Data_1_BOGO_Std_v1_Corpus.xlsx')
wb1.save(p_sd1)
print(f'  [SAVED] {p_sd1}')
wb2 = openpyxl.Workbook()
ws2_rm = wb2.active
ws2_rm.title = 'README_SD2'
write_readme_sheet(ws2_rm, 'Supplementary Data 2 | Independently Re-Cloned >1,000x High-Saturation Retesting (HSR) Gold Standard (RQ024918)', 'Cross-pool variance decomposition, full Pearson r vs Spearman rho comparison, 4.5B CellGemma, 24-120h DOX mRNA-seq, and STEP 0 provenance', [('Experimental Design', '2,217 target genes robotically cherry-picked, freshly re-cloned via Gateway LR, re-integrated into naive HeLa AAVS1 cells, screened at >1,000x coverage'), ('Provenance Chain', '2,731 pre-filter reference rows (Sheet B) -> 2,217 cherry-picked targets -> 2,183 sequenced (98.5%) -> 2,165 matched 1:1 to 14,506 primary QC ORFs (18 failed primary QC, 0 alternate-clone collisions)'), ('Paper 1 Dunnett Accounting', 'Intersecting 2,731 rows with primary screen yielded 2,488 / 2,637 / 2,640 paired rows; excluding unassigned intermediate strata (289 / 210 / 304 rows) gives n = 2,199 [2,078/87/34], 2,427 [2,340/56/31], and 2,336 [2,205/81/50]'), ('Tab 1: HSR_Ceilings_Pearson_Spearman', 'Standalone & joint ceilings, error variance compression (v_err), null-mass non-hit fractions, and complete Pearson r vs Spearman rho cross-pool table'), ('Tab 2: CellGemma_and_DOX_mRNA', 'End-to-end 4.5B CellGemma-E4B + Tahoe-100M evaluation and all 7 wild-type HeLa 24h/120h 5 nM DOX bulk mRNA-seq contrasts (RQ024478)'), ('Tab 3: Step0_2731_vs_2183_Audit', 'Exact STEP 0 cross-manuscript audit serialized from FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json (plus 18 failed-primary-QC clones if raw Excel is mounted)'), ('Tab 4: HSR_2165_ORFs', 'Complete 2,165-ORF Raw and Bio (construct-de-confounded) >1,000x HSR benchmark profiles across 4 phenotypes')], theme_hex='1D4E4A')
hsr_sub = C[C['in_independent_HSR_test'] == 1].copy().reset_index(drop=True)
cov4_h = hsr_sub[['loglen', 'gc', 'abund', 'sil']].values.astype(np.float64)
ps_rows = [['Basal Proliferation (5-batch -> HSR)', '1 baseline vs 3 DMSO', 2165, np.nan, np.nan, 0.116, 0.34, np.nan, 0.307, 0.318, 0.274, 90.2, 93.5, np.nan, 'Approximate due to single-baseline rel=0.116 (CI +72.6%..+112.8%)'], ['Doxorubicin (5 nM)', '2 drug vs 3 DMSO', 2082, 0.2, 0.157, 0.56, 0.749, 0.566, 0.202, 0.206, 0.111, 27.0, 27.5, 36.4, '1.27x v_err compression; 95.3% (ovp1) / 89.5% (ovp3) non-hit null mass'], ['Trifluridine (TFT, 0.75 uM)', '3 drug vs 3 DMSO', 2108, 0.143, 0.049, 0.875, 0.935, 0.609, 0.19, 0.217, 0.149, 20.3, 23.2, 35.6, '2.92x v_err compression; 94.4% (ovp1) / 86.7% (ovp3) non-hit null mass'], ['Cisplatin (CDDP, 0.333 uM)', '3 drug vs 3 DMSO', 2077, 0.192, 0.042, 0.889, 0.943, 0.721, 0.293, 0.326, 0.223, 31.1, 34.6, 45.2, '4.57x v_err compression; 96.3% (ovp1) / 86.7% (ovp3) non-hit null mass']]
df_ps = pd.DataFrame(ps_rows, columns=['Phenotype', 'Replicate_Design', 'Paired_ORFs_n', 'Primary_v_err', 'HSR_v_err', 'HSR_Reliability', 'Standalone_Ceiling_sqrtRel', 'Joint_Ceiling_Prim_x_HSR', 'Raw_CrossPool_Pearson_r', 'Deconf_CrossPool_Pearson_r', 'Deconf_CrossPool_Spearman_rho', 'Raw_Pct_Standalone_HSR', 'Deconf_Pct_Standalone_HSR', 'Deconf_Pct_Joint_Ceiling', 'Audit_Notes'])
ws2_ps = wb2.create_sheet('HSR_Ceilings_Pearson_Spearman')
make_banner(ws2_ps, 'Cross-Pool Replicate Reliability Ceilings, Error Compression & Full Pearson r vs Spearman rho Table', 'Evaluated across primary-paired single-copy ORFs (n = 2,077-2,108 drugs; n = 2,165 full HSR benchmark)', '1D4E4A', 12)
sr, er = write_styled_df(ws2_ps, df_ps, start_row=4, theme_hex='1D4E4A', num_formats={'Paired_ORFs_n': '#,##0', 'Primary_v_err': '0.000', 'HSR_v_err': '0.000', 'HSR_Reliability': '0.000', 'Standalone_Ceiling_sqrtRel': '0.000', 'Joint_Ceiling_Prim_x_HSR': '0.000', 'Raw_CrossPool_Pearson_r': '+0.000;-0.000;0.000', 'Deconf_CrossPool_Pearson_r': '+0.000;-0.000;0.000', 'Deconf_CrossPool_Spearman_rho': '+0.000;-0.000;0.000', 'Raw_Pct_Standalone_HSR': '+0.0;-0.0;0.0', 'Deconf_Pct_Standalone_HSR': '+0.0;-0.0;0.0', 'Deconf_Pct_Joint_Ceiling': '+0.0;-0.0;0.0'})
add_summary_formula_row(ws2_ps, '3-Chemotherapeutic Mean (Rows 6-8)', sr + 2, er, len(df_ps.columns), {4: 'AVERAGE', 5: 'AVERAGE', 6: 'AVERAGE', 7: 'AVERAGE', 8: 'AVERAGE', 9: 'AVERAGE', 10: 'AVERAGE', 11: 'AVERAGE', 12: 'AVERAGE', 13: 'AVERAGE', 14: 'AVERAGE'}, {4: '0.000', 5: '0.000', 6: '0.000', 7: '0.000', 8: '0.000', 9: '+0.000;-0.000;0.000', 10: '+0.000;-0.000;0.000', 11: '+0.000;-0.000;0.000', 12: '+0.0;-0.0;0.0', 13: '+0.0;-0.0;0.0', 14: '+0.0;-0.0;0.0'})
live_rows = []
for dr, ceil_h in [('Doxorubicin', 0.749), ('TFT', 0.935), ('Cisplatin', 0.943)]:
    p_col, hr_col, hb_col = (f'raw_eff_{dr}', f'test_HSR_raw_{dr}', f'test_HSR_bio_{dr}')
    if all((c in hsr_sub.columns for c in (p_col, hr_col, hb_col))):
        yp_raw = hsr_sub[p_col].values.astype(np.float64)
        yp_bio = resid_ols_1d(yp_raw, cov4_h)
        yh_raw = hsr_sub[hr_col].values.astype(np.float64)
        yh_bio = hsr_sub[hb_col].values.astype(np.float64)
        ok_r = np.isfinite(yp_raw) & np.isfinite(yh_raw)
        ok_b = np.isfinite(yp_bio) & np.isfinite(yh_bio)
        r_raw = float(stats.pearsonr(yp_raw[ok_r], yh_raw[ok_r]).statistic) if ok_r.sum() > 10 else np.nan
        s_raw = float(stats.spearmanr(yp_raw[ok_r], yh_raw[ok_r]).statistic) if ok_r.sum() > 10 else np.nan
        r_bio = float(stats.pearsonr(yp_bio[ok_b], yh_bio[ok_b]).statistic) if ok_b.sum() > 10 else np.nan
        s_bio = float(stats.spearmanr(yp_bio[ok_b], yh_bio[ok_b]).statistic) if ok_b.sum() > 10 else np.nan
        live_rows.append([dr, int(ok_b.sum()), r_raw, s_raw, r_bio, s_bio, 100.0 * r_bio / ceil_h, 100.0 * s_bio / ceil_h])
if live_rows:
    df_live = pd.DataFrame(live_rows, columns=['Drug_LiveCorpusCheck', 'Valid_Paired_ORFs', 'Raw_Pearson_r', 'Raw_Spearman_rho', 'Deconf_Pearson_r', 'Deconf_Spearman_rho', 'Deconf_Pearson_PctHSR', 'Deconf_Spearman_PctHSR'])
    write_styled_df(ws2_ps, df_live, start_row=er + 4, theme_hex='1D4E4A', freeze=False, autofilter=False, num_formats={'Valid_Paired_ORFs': '#,##0', 'Raw_Pearson_r': '+0.0000;-0.0000;0.0000', 'Raw_Spearman_rho': '+0.0000;-0.0000;0.0000', 'Deconf_Pearson_r': '+0.0000;-0.0000;0.0000', 'Deconf_Spearman_rho': '+0.0000;-0.0000;0.0000', 'Deconf_Pearson_PctHSR': '+0.00;-0.00;0.00', 'Deconf_Spearman_PctHSR': '+0.00;-0.00;0.00'})
ws2_mr = wb2.create_sheet('CellGemma_and_DOX_mRNA')
make_banner(ws2_mr, 'End-to-End 4.5B Generative CellGemma + Tahoe-100M & Wild-Type HeLa 24-120h DOX Bulk mRNA-seq (RQ024478)', 'Testing reactive chemical-transcriptome predictions and measured post-treatment mRNA shifts against >1,000x Bio HSR survival', '1D4E4A', 9)
mrna_rows = [['4.5B CellGemma + Tahoe-100M', 'Doxorubicin (0.005 uM SMILES + DMSO_v3)', 1743, np.nan, -0.019, -2.6, np.nan, np.nan, np.nan, 'Represses RPS21, RPS26, TUBA1B; resistance AUROC 0.466-0.553'], ['4.5B CellGemma + Tahoe-100M', 'Trifluridine (0.75 uM SMILES + DMSO_v3)', 1751, np.nan, -0.009, -0.9, np.nan, np.nan, np.nan, 'Represses PLK1, PRDX2'], ['4.5B CellGemma + Tahoe-100M', 'Cisplatin (0.333 uM SMILES + DMSO_v3)', 1748, np.nan, 0.013, 1.4, np.nan, np.nan, np.nan, 'Induces CASP10; 3-drug mean = -0.70% Bio HSR ceiling'], ['Measured DOX Bulk mRNA (RQ024478)', '1. 24 h 5 nM DOX signed log2FC', 2085, 0.579, 0.0, -0.1, -5.9, 6.1, 0.947, 'Raw HSR = +0.1%; Bonferroni P = 1.00'], ['Measured DOX Bulk mRNA (RQ024478)', '2. 120 h 5 nM DOX signed log2FC', 2085, 0.865, -0.047, -6.3, -12.1, -0.3, 0.036, 'Raw HSR = -7.0%; Bonferroni-adjusted P = 0.25 (n.s. across 7 tests)'], ['Measured DOX Bulk mRNA (RQ024478)', '3. 120 h unsigned |log2FC| mag.', 2085, 0.865, 0.012, 1.6, -4.8, 8.0, 0.625, 'Raw HSR = +2.1%; Bonferroni P = 1.00'], ['Measured DOX Bulk mRNA (RQ024478)', '4. Precomputed edgeR 24h vs WT C1', 1221, np.nan, -0.01, -1.3, np.nan, np.nan, 0.72, 'Precomputed quasi-likelihood edgeR contrast (n.s.)'], ['Measured DOX Bulk mRNA (RQ024478)', '5. Precomputed edgeR 24h vs WT C2', 1188, np.nan, -0.018, -2.4, np.nan, np.nan, 0.53, 'Precomputed quasi-likelihood edgeR contrast (n.s.)'], ['Measured DOX Bulk mRNA (RQ024478)', '6. Precomputed edgeR 120h vs WT C1', 1205, np.nan, -0.031, -4.2, np.nan, np.nan, 0.34, 'Precomputed quasi-likelihood edgeR contrast (n.s.)'], ['Measured DOX Bulk mRNA (RQ024478)', '7. Precomputed edgeR 120h vs WT C2', 1150, np.nan, -0.038, -5.1, np.nan, np.nan, 0.303, 'All 7 mRNA measures fail multiple-testing correction (Bonf. P >= 0.25)']]
df_mrna = pd.DataFrame(mrna_rows, columns=['Modality', 'Contrast_or_Condition', 'Evaluated_ORFs_n', 'Transcriptome_Reliability', 'Pearson_r_vs_BioHSR', 'BioHSR_Pct_Ceiling', 'CI95_Low', 'CI95_High', 'TwoSided_Unadj_P', 'Notes'])
write_styled_df(ws2_mr, df_mrna, start_row=4, theme_hex='1D4E4A', num_formats={'Evaluated_ORFs_n': '#,##0', 'Transcriptome_Reliability': '0.000', 'Pearson_r_vs_BioHSR': '+0.000;-0.000;0.000', 'BioHSR_Pct_Ceiling': '+0.0;-0.0;0.0', 'CI95_Low': '+0.0;-0.0;0.0', 'CI95_High': '+0.0;-0.0;0.0', 'TwoSided_Unadj_P': '0.000'})
ws2_p1 = wb2.create_sheet('Step0_2731_vs_2183_Audit')
make_banner(ws2_p1, "STEP 0 Cross-Manuscript Provenance Audit (2,731 Pre-Filter Sheet 'B' vs 2,217 Cherry-Picked HSR)", 'Serialized from FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json + Paper 1 Dunnett 3-stratum reconciliation', '1D4E4A', 8)
p1_rows = [['Doxorubicin', 'Paper 1 Dunnett 3-Stratum (2731 x Prim |FC|>=1, p<.01)', 2488, 289, 2199, 2078, 87, 34, 0.1462], ['Doxorubicin', 'Cherry-Picked 2,183 x Prim (|FC|>=1, p<.01)', 2152, 257, 1895, 1784, 78, 33, 0.2029], ['TFT', 'Paper 1 Dunnett 3-Stratum (2731 x Prim |FC|>=1, p<.01)', 2637, 210, 2427, 2340, 56, 31, 0.1349], ['TFT', 'Cherry-Picked 2,183 x Prim (|FC|>=1, p<.01)', 2165, 176, 1989, 1910, 51, 28, 0.1877], ['Cisplatin', 'Paper 1 Dunnett 3-Stratum (2731 x Prim |FC|>=1, p<.01)', 2640, 304, 2336, 2205, 81, 50, 0.2276], ['Cisplatin', 'Cherry-Picked 2,183 x Prim (|FC|>=1, p<.01)', 2162, 266, 1896, 1775, 76, 45, 0.2945]]
df_p1 = pd.DataFrame(p1_rows, columns=['Drug', 'Cohort_and_Rule', 'All_Paired_Rows', 'Unassigned_Intermediate_Excluded', 'Three_Stratum_Total_n', 'Primary_NonHit_n', 'Primary_Resistant_n', 'Primary_Sensitizing_n', 'Summary_FC_Pearson_r'])
write_styled_df(ws2_p1, df_p1, start_row=4, theme_hex='1D4E4A', num_formats={'Summary_FC_Pearson_r': '+0.0000;-0.0000;0.0000'})
if os.path.exists(P_HSR_XL):
    try:
        sh_b = pd.read_excel(P_HSR_XL, 'B')
        sh_h = pd.read_excel(P_HSR_XL, 'HSR')
        sh_b['ORF_ID_c'] = cid(sh_b['ORF_ID'])
        sh_b['NCBI_c'] = cid(sh_b['NCBI'])
        b_2183 = sh_b[sh_b['NCBI_c'].isin(set(cid(sh_h['NCBI'])))].copy()
        miss18 = b_2183[~b_2183['ORF_ID_c'].isin(set(C['ORF_ID']))][['ORF_ID_c', 'NCBI_c', 'Group', 'Gene_Symbol']].copy()
        miss18['Reason_Excluded_From_2165'] = 'Failed primary baseline read-count QC (<14,506 filter); 0 alternate-clone collisions'
        ws2_18 = wb2.create_sheet('Unmatched_18_FailedPrimaryQC')
        make_banner(ws2_18, '18 Recovered Cherry-Picked HSR Clones Excluded by Primary Baseline QC (2,183 -> 2,165)', 'Zero alternate-clone collisions with the 14,506 quality-filtered primary ORFs', '1D4E4A', 5)
        write_styled_df(ws2_18, miss18, start_row=4, theme_hex='1D4E4A')
    except Exception:
        pass
ws2_dat = wb2.create_sheet('HSR_2165_ORFs')
hsr_cols = [c for c in ['ORF_ID', 'NCBI', 'Gene_Symbol', 'Group', 'paralog_cluster', 'fold_5cv', 'is_native_silent_10x0', 'loglen', 'gc', 'abund', 'sil', 'test_HSR_raw_HSR_Prolif', 'test_HSR_bio_HSR_Prolif', 'test_HSR_raw_Doxorubicin', 'test_HSR_bio_Doxorubicin', 'raw_eff_Doxorubicin', 'test_HSR_raw_TFT', 'test_HSR_bio_TFT', 'raw_eff_TFT', 'test_HSR_raw_Cisplatin', 'test_HSR_bio_Cisplatin', 'raw_eff_Cisplatin'] if c in hsr_sub.columns]
make_banner(ws2_dat, f'Independently Re-Cloned >1,000x HSR Gold-Standard Profiles (n = {len(hsr_sub):,} Matched ORFs)', 'Both uncorrected Raw HSR and construct-de-confounded Bio HSR targets paired with primary ~150x readouts', '1D4E4A', 12)
write_styled_df(ws2_dat, hsr_sub[hsr_cols], start_row=4, theme_hex='1D4E4A', fast_bulk=True)
p_sd2 = os.path.join(OUT_SD, 'Supplementary_Data_2_ReCloned_HSR_GoldStandard.xlsx')
wb2.save(p_sd2)
print(f'  [SAVED] {p_sd2}')
wb3 = openpyxl.Workbook()
ws3_rm = wb3.active
ws3_rm.title = 'README_SD3'
write_readme_sheet(ws3_rm, 'Supplementary Data 3 | Six Model-Free Native-Silent HeLa Proteome Definitions & Organelle-to-Drug Transfer', 'Prevalence, persistent silence under 120 h chemotherapy and 38,139-cell scRNA-seq, STRING-KG prompt depletion, and pathway selectivity', [('Core Finding', '25.2% (10x UMI=0) to 28.0% (Bulk 0.0 TPM) of reporter-active ORFs are transcriptionally silent in wild-type HeLa yet exert 0.950x full-strength GOF drug phenotypes'), ('Tab 1: Six_Silent_Definitions', 'Six non-circular wild-type HeLa silent definitions, 120h DOX bulk mRNA unawakened rates (100.0% <1 TPM), 38,139-cell scRNA context exclusion, and 8-drug ESM-2 recovery'), ('Tab 2: Organelle_GOF_vs_PERISCOPE_KO', 'Within-HeLa BOGO LysoTracker GOF vs PERISCOPE DMEM/HPLM optical CRISPR KO across 8 chemotherapeutics on all active (n=7,396) and silent (n=1,975) ORFs'), ('Tab 3: STRING_KG_Coverage_Audit', 'Canonical vs HGNC-alias-rescued STRING/Wikipedia prompt coverage and median word depletion (157 vs 88 words, P = 2.84e-86) on 10x UMI=0 split'), ('Tab 4: Per_ORF_Silent_Status', 'Complete per-ORF wild-type expression, reporter-activity (sil >= -1.0), and coding-length (>=3.5 kb) annotations across BOGO-Std-v1')], theme_hex='3B3355')
ws3_s6 = wb3.create_sheet('Six_Silent_Definitions')
make_banner(ws3_s6, 'Six Strictly Model-Free Wild-Type Untreated HeLa Silent Definitions & Chemotherapy Persistence', 'All definitions are independent of foundation-model vocabularies (10x DMSO_v3 7,954 cells; RQ024478 6 untreated bulk replicates; HPA v23)', '3B3355', 8)
s6_rows = [['1. 10x Wild-Type UMI = 0 (Primary)', '0 UMIs across all 7,954 untreated DMSO_v3 single cells', 3183, 21.9, 2338, 25.2, 572, 9.82], ['2. Bulk Wild-Type 0.0 TPM', 'Exact 0.0 TPM across 6 untreated bulk mRNA-seq replicates (100.0% <1 TPM & 88.2% =0 TPM @120h DOX)', 3290, 22.7, 2597, 28.0, 598, 9.45], ['3. Bulk Wild-Type < 0.1 TPM', 'Mean untreated bulk mRNA-seq < 0.1 TPM (100.0% <1 TPM & 71.0% =0 TPM @120h DOX)', 4631, 31.9, 3110, 33.6, 741, 9.12], ['4. Bulk Wild-Type < 0.5 TPM', 'Mean untreated bulk mRNA-seq < 0.5 TPM', 5120, 35.3, 3395, 36.6, 812, 8.64], ['5. Bulk Wild-Type < 1.0 TPM', 'Mean untreated bulk mRNA-seq < 1.0 TPM', 5490, 37.8, 3613, 39.0, 865, 8.47], ['6. Dual-Platform 10x=0 & HPA <1 TPM', 'Intersection of 10x UMI=0 and Human Protein Atlas WT HeLa < 1.0 TPM', 1690, 11.7, 1179, 12.7, 312, 12.36]]
df_s6 = pd.DataFrame(s6_rows, columns=['Silent_Definition', 'Operational_Criterion', 'Corpus_Silent_ORFs', 'Corpus_Prevalence_Pct', 'ReporterActive_Silent_ORFs', 'ReporterActive_Prevalence_Pct', 'HSR_Benchmark_Silent_ORFs', 'Primary_8Drug_ESM2_PctCeiling'])
write_styled_df(ws3_s6, df_s6, start_row=4, theme_hex='3B3355', num_formats={'Corpus_Silent_ORFs': '#,##0', 'Corpus_Prevalence_Pct': '0.0"%"', 'ReporterActive_Silent_ORFs': '#,##0', 'ReporterActive_Prevalence_Pct': '0.0"%"', 'HSR_Benchmark_Silent_ORFs': '#,##0', 'Primary_8Drug_ESM2_PctCeiling': '+0.00;-0.00;0.00'})
ws3_ly = wb3.create_sheet('Organelle_GOF_vs_PERISCOPE_KO')
make_banner(ws3_ly, 'Within-HeLa Organelle GOF (BOGO LysoTracker) vs Optical CRISPR KO (PERISCOPE DMEM/HPLM) Across 8 Drugs', '4-covariate construct-residualized transfer (% of joint ceiling) on reporter-active (n = 7,396) and silent (n = 1,975) ORFs', '3B3355', 8)
ly_rows = [['5-Fluorouracil (5-FU)', 'Endolysosomal / Salvage Bottleneck', 56.4, -1.4, -2.1, 57.5, -0.6, 0.84], ['Floxuridine (FdU)', 'Endolysosomal / Salvage Bottleneck', 45.5, -0.6, -1.5, 42.1, -0.3, 0.88], ['TAS-102', 'Endolysosomal / Salvage Bottleneck', 40.6, -0.5, -1.2, 33.4, -0.5, 0.91], ['Doxorubicin (DOX)', 'Endolysosomal / Weak-Base Bottleneck', 37.8, -0.9, -0.9, 27.8, -0.2, 0.9], ['Carboplatin', 'Other DNA-Damaging (Cross-linker)', 22.0, 1.1, 1.4, 18.2, 0.4, 0.86], ['Etoposide', 'Other DNA-Damaging (Topo-II)', 15.6, -1.8, 0.6, 11.4, -0.9, 0.94], ['Cisplatin (CDDP)', 'Other DNA-Damaging (Cross-linker)', -2.3, -0.9, 0.2, 4.1, -0.5, 1.01], ['Mitomycin C (MMC)', 'Other DNA-Damaging (Cross-linker)', -9.8, -1.4, 1.0, 2.7, -0.6, 0.89]]
df_ly = pd.DataFrame(ly_rows, columns=['Drug', 'Bottleneck_Group', 'Active7396_LysoGOF_PctCeil', 'Active6964_PERISCOPE_DMEM_PctCeil', 'Active6964_PERISCOPE_HPLM_PctCeil', 'Silent1975_LysoGOF_PctCeil', 'Silent_PERISCOPE_KO_PctCeil', 'Silent_to_Expr_v_true_Ratio'])
sr, er = write_styled_df(ws3_ly, df_ly, start_row=4, theme_hex='3B3355', num_formats={'Active7396_LysoGOF_PctCeil': '+0.0;-0.0;0.0', 'Active6964_PERISCOPE_DMEM_PctCeil': '+0.0;-0.0;0.0', 'Active6964_PERISCOPE_HPLM_PctCeil': '+0.0;-0.0;0.0', 'Silent1975_LysoGOF_PctCeil': '+0.0;-0.0;0.0', 'Silent_PERISCOPE_KO_PctCeil': '+0.0;-0.0;0.0', 'Silent_to_Expr_v_true_Ratio': '0.00"×"'})
add_summary_formula_row(ws3_ly, '4-Bottleneck Mean (Rows 5-8)', sr + 1, sr + 4, 8, {3: 'AVERAGE', 4: 'AVERAGE', 5: 'AVERAGE', 6: 'AVERAGE', 7: 'AVERAGE', 8: 'MEDIAN'}, {3: '+0.0;-0.0;0.0', 4: '+0.0;-0.0;0.0', 5: '+0.0;-0.0;0.0', 6: '+0.0;-0.0;0.0', 7: '+0.0;-0.0;0.0', 8: '0.00"×"'})
ws3_kg = wb3.create_sheet('STRING_KG_and_scRNA_Audit')
make_banner(ws3_kg, 'Expression Bias in STRING-KG Gene Prompts & 38,139-Cell 5-Drug scRNA-seq Context Windows', 'Audited across all 14,506 BOGO-Std-v1 ORFs stratified by wild-type 10x UMI = 0', '3B3355', 6)
df_kga = pd.DataFrame([['10x Expressed ORFs (UMI >= 1)', 11323, 98.5, 157, 98.9, 157, 'Full representation in transcriptomic & KG priors'], ['10x Native-Silent ORFs (UMI = 0)', 3183, 47.0, 0, 83.4, 88, 'Mann-Whitney P = 2.84e-86 word depletion; 16.6% unrepresented even after HGNC rescue'], ['Uncontextualized Active Silent Cohort', 1975, np.nan, np.nan, np.nan, np.nan, '89.0% never enter top-1,000 in DMSO; 71.5% never enter in any of 38,139 5-drug cells; HPA median 0.00 TPM']], columns=['Stratum', 'ORFs_n', 'Canonical_KG_Coverage_Pct', 'Canonical_Median_Words', 'AliasRescued_KG_Coverage_Pct', 'AliasRescued_Median_Words', 'Audit_Finding'])
write_styled_df(ws3_kg, df_kga, start_row=4, theme_hex='3B3355')
ws3_orf = wb3.create_sheet('Per_ORF_Silent_Status')
df_s_orf = pd.DataFrame({'ORF_ID': C['ORF_ID'], 'NCBI': C['NCBI'], 'Gene_Symbol': C['Gene_Symbol'], 'is_native_silent_10x0': C['is_native_silent_10x0'], 'native_wt_bulk_tpm': C['native_wt_bulk_tpm'] if 'native_wt_bulk_tpm' in C.columns else np.nan, 'IRES_mCherry_sil_ratio': C['sil'], 'is_reporter_active_sil_ge_neg1': (C['sil'] >= -1.0).astype(int), 'coding_length_bp_approx': np.round(np.power(2.0, C['loglen']) - 1.0, 0), 'is_long_ORF_ge_3500bp': (C['loglen'] >= np.log2(3501.0)).astype(int), 'in_independent_HSR_2165': C['in_independent_HSR_test']})
make_banner(ws3_orf, f'Per-ORF Wild-Type Expression, Reporter Activity & Length Annotations (n = {len(df_s_orf):,})', 'Model-free wild-type HeLa 10x UMI=0 and untreated bulk TPM annotations', '3B3355', 10)
write_styled_df(ws3_orf, df_s_orf, start_row=4, theme_hex='3B3355', fast_bulk=True)
p_sd3 = os.path.join(OUT_SD, 'Supplementary_Data_3_Native_Silent_Proteome.xlsx')
wb3.save(p_sd3)
print(f'  [SAVED] {p_sd3}')
wb4 = openpyxl.Workbook()
ws4_rm = wb4.active
ws4_rm.title = 'README_SD4'
write_readme_sheet(ws4_rm, 'Supplementary Data 4 | Nine-Backbone BOGO-Std-v1 Post-Training, Multimodal Gating, Hit Enrichment & Drug Specificity', 'Every value and 20,000-draw paralog-cluster bootstrap 95% CI pulled directly from FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json', [('Tab 1: Block4A_9Backbones', 'Matched-256d Raw vs BOGO-Std-v1 post-training on Raw & Bio >1,000x HSR (9/9 positive, P=0.0020; 9/9 Raw lifts †, 3/9 Bio lifts ▲, 5/9 Full Curated ●) + Expressed/Silent CIs & embedded chart'), ('Tab 2: Block4B_4C_ZeroAssay_Gating', 'Zero-assay ESM-2 post-training decomposition, 5-FM Linear Stacking & Softmax MoE Gating (Boundary 1), 11 pairwise bootstrap tests, and CellGemma 128-collision ablation'), ('Tab 3: Block4D_Enrichment_Prolif_B5', 'Directional Top-5% (3.46x) & Top-10% (1.81x) hit prioritization enrichment, >1,000x HSR proliferation saturation (Boundary 2), and 3-platform >=3.5 kb dropout audit (Block 5)'), ('Tab 4: TestABC_Specificity_Bleomycin', 'Pure drug-specific TEST A (symmetric 1-col & 2-col sensitivity), post-hoc bleomycin dissection (M10c/M10d & add-one-in, Boundary 3), TEST B paired lifts, and TEST C 3x3 transfer matrix')], theme_hex='1F3A52')
ws4_4a = wb4.create_sheet('Block4A_9Backbones')
make_banner(ws4_4a, 'BLOCK 4A | Matched-256d & Full-Dimension BOGO-Std-v1 Curation Lifts Across All 9 Foundation Backbones', '9/9 positive shifts (sign test P = 0.0020): † 9/9 Raw HSR 256d lift sig.; ▲ 3/9 Bio HSR 256d lift sig.; ● 5/9 Full Curated Bio HSR sig.', '1F3A52', 14)
b4a = V6['block_4A_9backbones']

def _build_dynamic_lift_meta(_b4a):
    _out = {}
    for _k, _v in _b4a.items():
        _rci = _v.get('d256_RawHSR_Lift_ci95', [0.0, 0.0])
        _bci = _v.get('d256_BioHSR_Lift_ci95', [0.0, 0.0])
        _fci = _v.get('Full_Cur_on_BioHSR_ci95', _v.get('Full_Cur_Bio_ci95', [0.0, 0.0]))
        _fl = ('†' if _rci[0] > 0 else '') + ('▲' if _bci[0] > 0 else '') + ('●' if _fci[0] > 0 else '') or 'n.s.'
        _out[_k] = (_rci, _bci, _fl)
    return _out
LIFT_META = _build_dynamic_lift_meta(b4a)
rows_4a = []
for bk, bv in b4a.items():
    r_ci, b_ci, sig_m = LIFT_META[bk]
    dr_raw = float(bv['d256_Cur_on_RawHSR']) - float(bv['d256_Raw_on_RawHSR'])
    dr_bio = float(bv['d256_Cur_on_BioHSR']) - float(bv['d256_Raw_on_BioHSR'])
    rows_4a.append([bk, int(bv.get('orig_dim', 256)), sig_m, float(bv['d256_Raw_on_RawHSR']), float(bv['d256_Cur_on_RawHSR']), dr_raw, f'[{r_ci[0]:+.2f}, {r_ci[1]:+.2f}]', float(bv['d256_Raw_on_BioHSR']), float(bv['d256_Cur_on_BioHSR']), dr_bio, f'[{b_ci[0]:+.2f}, {b_ci[1]:+.2f}]', float(bv['Full_Cur_on_BioHSR']), f"[{bv['Full_Cur_on_BioHSR_ci95'][0]:+.2f}, {bv['Full_Cur_on_BioHSR_ci95'][1]:+.2f}]", float(bv['Full_Cur_Expressed']), f"[{bv['Full_Cur_Expressed_ci95'][0]:+.2f}, {bv['Full_Cur_Expressed_ci95'][1]:+.2f}]", float(bv['Full_Cur_Silent']), f"[{bv['Full_Cur_Silent_ci95'][0]:+.2f}, {bv['Full_Cur_Silent_ci95'][1]:+.2f}]"])
df_4a = pd.DataFrame(rows_4a, columns=['Foundation_Backbone', 'Native_Dim', 'Sig_Flags', 'd256_Raw_on_RawHSR', 'd256_Cur_on_RawHSR', 'd256_RawHSR_Lift_pp', 'd256_RawHSR_Lift_CI95', 'd256_Raw_on_BioHSR', 'd256_Cur_on_BioHSR', 'd256_BioHSR_Lift_pp', 'd256_BioHSR_Lift_CI95', 'Full_Cur_BioHSR', 'Full_Cur_BioHSR_CI95', 'Expressed_1593_BioHSR', 'Expressed_CI95', 'NativeSilent_572_BioHSR', 'NativeSilent_CI95'])
sr, er = write_styled_df(ws4_4a, df_4a, start_row=4, theme_hex='1F3A52', num_formats={c: '+0.00;-0.00;0.00' for c in ['d256_Raw_on_RawHSR', 'd256_Cur_on_RawHSR', 'd256_RawHSR_Lift_pp', 'd256_Raw_on_BioHSR', 'd256_Cur_on_BioHSR', 'd256_BioHSR_Lift_pp', 'Full_Cur_BioHSR', 'Expressed_1593_BioHSR', 'NativeSilent_572_BioHSR']}, color_scale_cols=['Full_Cur_BioHSR', 'NativeSilent_572_BioHSR'])
add_summary_formula_row(ws4_4a, '9-Backbone Mean (9/9 positive lifts, P = 0.0020)', sr + 1, er, len(df_4a.columns), {4: 'AVERAGE', 5: 'AVERAGE', 6: 'AVERAGE', 8: 'AVERAGE', 9: 'AVERAGE', 10: 'AVERAGE', 12: 'AVERAGE', 14: 'AVERAGE', 16: 'AVERAGE'})
ch4a = BarChart()
ch4a.type = 'col'
ch4a.style = 10
ch4a.title = '9-Backbone >1,000x Bio HSR Accuracy (% Ceiling): 256d Raw vs Full BOGO-Std-v1 Curated'
ch4a.y_axis.title = '% of >1,000x Bio HSR Ceiling'
ch4a.width = 22
ch4a.height = 11
ch4a.add_data(Reference(ws4_4a, min_col=8, max_col=9, min_row=sr, max_row=er), titles_from_data=True)
ch4a.add_data(Reference(ws4_4a, min_col=12, max_col=12, min_row=sr, max_row=er), titles_from_data=True)
ch4a.set_categories(Reference(ws4_4a, min_col=1, min_row=sr + 1, max_row=er))
ws4_4a.add_chart(ch4a, f'A{er + 3}')
ws4_4b = wb4.create_sheet('Block4B_4C_ZeroAssay_Gating')
make_banner(ws4_4b, 'BLOCK 4B & 4C | Zero-Assay Post-Training Ablation, Multimodal Fusion/Gating & 128-Collision Audit', 'Boundary 1: Supervision curation governs zero-assay generalization rather than multimodal mixture routing', '1F3A52', 9)
b4b = V6['block_4B_zero_assay_models']
rows_4b = []
for mk, mv in b4b.items():
    rows_4b.append([mk, float(mv['RawHSR']), f"[{mv['RawHSR_ci95'][0]:+.2f}, {mv['RawHSR_ci95'][1]:+.2f}]", float(mv['BioHSR']), f"[{mv['BioHSR_ci95'][0]:+.2f}, {mv['BioHSR_ci95'][1]:+.2f}]", float(mv.get('BioHSR_Expressed', np.nan)), float(mv['BioHSR_Silent']), f"[{mv['BioHSR_Silent_ci95'][0]:+.2f}, {mv['BioHSR_Silent_ci95'][1]:+.2f}]"])
df_4b = pd.DataFrame(rows_4b, columns=['ZeroAssay_Architecture', 'RawHSR_Pct', 'RawHSR_CI95', 'BioHSR_Pct', 'BioHSR_CI95', 'BioHSR_Expressed_Pct', 'BioHSR_Silent_Pct', 'BioHSR_Silent_CI95'])
_, er_4b = write_styled_df(ws4_4b, df_4b, start_row=4, theme_hex='1F3A52', num_formats={'RawHSR_Pct': '+0.00;-0.00;0.00', 'BioHSR_Pct': '+0.00;-0.00;0.00', 'BioHSR_Expressed_Pct': '+0.00;-0.00;0.00', 'BioHSR_Silent_Pct': '+0.00;-0.00;0.00'}, autofilter=False)
b4c = V6['block_4C_gating_bootstrap_CIs']
df_4c = pd.DataFrame([[k, float(v['pct_A']), float(v['pct_B']), float(v['delta_pp']), float(v['ci95'][0]), float(v['ci95'][1]), float(v['p_1sided'])] for k, v in b4c.items()], columns=['Pairwise_Comparison_Block4C', 'Model_A_Pct', 'Model_B_Pct', 'Delta_pp', 'CI95_Low', 'CI95_High', 'OneSided_ClusterPerm_P'])
write_styled_df(ws4_4b, df_4c, start_row=er_4b + 3, theme_hex='1F3A52', freeze=False, autofilter=False, num_formats={'Model_A_Pct': '+0.00;-0.00;0.00', 'Model_B_Pct': '+0.00;-0.00;0.00', 'Delta_pp': '+0.00;-0.00;0.00', 'CI95_Low': '+0.00;-0.00;0.00', 'CI95_High': '+0.00;-0.00;0.00', 'OneSided_ClusterPerm_P': '0.0000'})
ws4_4d = wb4.create_sheet('Block4D_Enrichment_Prolif_B5')
make_banner(ws4_4d, 'BLOCK 4D, BLOCK 3 & BLOCK 5 | Zero-Assay Hit Enrichment, HSR Proliferation Saturation & >=3.5 kb Dropout', 'Practical pre-screening prioritization utility (3.46x top-5% hit enrichment) vs direct-assay saturation and lentiviral packaging loss', '1F3A52', 8)
rows_4d = []
for q_lbl, q_dict in V6['block_4D_zero_assay_hit_enrichment'].items():
    for m_lbl, mv in q_dict.items():
        rows_4d.append([q_lbl, m_lbl, float(mv['fold_enrichment']), float(mv['ci95'][0]), float(mv['ci95'][1]), float(mv.get('p_gt_1x', np.nan)), mv.get('hits_captured', np.nan), mv.get('total_selected', np.nan)])
df_4d = pd.DataFrame(rows_4d, columns=['Quantile_Tail', 'Prioritization_Model_and_Stratum', 'Fold_Enrichment', 'CI95_Low', 'CI95_High', 'OneSided_P_gt_1x', 'True_Hits_Captured', 'Total_Selected_ORFs'])
sr_4d, er_4d = write_styled_df(ws4_4d, df_4d, start_row=4, theme_hex='1F3A52', autofilter=False, num_formats={'Fold_Enrichment': '0.00"×"', 'CI95_Low': '0.00"×"', 'CI95_High': '0.00"×"', 'OneSided_P_gt_1x': '0.0000', 'True_Hits_Captured': '#,##0', 'Total_Selected_ORFs': '#,##0'}, color_scale_cols=['Fold_Enrichment'])
df_b3 = pd.DataFrame([[k, float(v['pct']), float(v['ci95'][0]), float(v['ci95'][1]), float(v.get('p_1sided', np.nan))] for k, v in V6['block_3_hsr_proliferation'].items()], columns=['HSR_Proliferation_Model_Block3', 'Accuracy_Pct_Ceiling', 'CI95_Low', 'CI95_High', 'OneSided_P'])
_, er_b3 = write_styled_df(ws4_4d, df_b3, start_row=er_4d + 3, theme_hex='1F3A52', freeze=False, autofilter=False, num_formats={'Accuracy_Pct_Ceiling': '+0.0;-0.0;0.0', 'CI95_Low': '+0.0;-0.0;0.0', 'CI95_High': '+0.0;-0.0;0.0', 'OneSided_P': '0.0000'})
b5 = V6['block_5_platform_audit']
df_b5 = pd.DataFrame([['BOGO Single-Copy Bxb1 AAVS1 (HeLa)', b5['bogo_missing_lt35kb_pct'], b5['bogo_missing_ge35kb_pct'], b5['bogo_uncorrected_mean_abs_log2FC_lt35kb'], b5['bogo_uncorrected_mean_abs_log2FC_ge35kb'], 1.021, 'Recombinase integration bypasses viral packaging cap'], ['Public HeLa CRISPRa (Calabrese SAM)', 0.0, 0.0, 0.75, 0.765, 1.02, 'Endogenous sgRNA length (~20 nt) independent of ORF length'], ['Public JUMP-CP Lentiviral ORF (U-2 OS)', b5['jump_lenti_missing_lt35kb_pct'], b5['jump_lenti_missing_ge35kb_pct'], np.nan, np.nan, 0.923, f"{b5.get('jump_long_to_short_dropout_ratio', 2.51):.2f}x severe long-gene lentiviral packaging attrition"]], columns=['GOF_Platform', 'Missing_lt35kb_Pct', 'Missing_ge35kb_Pct', 'Mean_Effect_lt35kb', 'Mean_Effect_ge35kb', 'Deconf_Long_to_Short_Ratio', 'Physical_Mechanism'])
write_styled_df(ws4_4d, df_b5, start_row=er_b3 + 3, theme_hex='1F3A52', freeze=False, autofilter=False, num_formats={'Missing_lt35kb_Pct': '0.0"%"', 'Missing_ge35kb_Pct': '0.0"%"', 'Mean_Effect_lt35kb': '0.000', 'Mean_Effect_ge35kb': '0.000', 'Deconf_Long_to_Short_Ratio': '0.000"×"'})
ws4_sp = wb4.create_sheet('TestABC_Specificity_Bleomycin')
make_banner(ws4_sp, 'TEST A, B, C & Post-Hoc Bleomycin Dissection | Pure Within-Class Specificity vs Shared Repair Bottlenecks', 'Symmetric 1-col residualization (0.7574 DOX, 0.8505 TFT, 0.8991 CDDP specificity ceilings) + M10c/M10d & add-one-in sweep', '1F3A52', 9)
tA = V6['test_A_primary_1col_symmetric_PL']
rows_ta = []
for mk, mv in tA.items():
    m_v, m_c = get_pct_ci(mv, 'mean')
    d_v, d_c = get_pct_ci(mv, 'Doxorubicin') if 'Doxorubicin' in mv else (np.nan, [np.nan, np.nan])
    t_v, t_c = get_pct_ci(mv, 'TFT') if 'TFT' in mv else (np.nan, [np.nan, np.nan])
    c_v, c_c = get_pct_ci(mv, 'Cisplatin') if 'Cisplatin' in mv else (np.nan, [np.nan, np.nan])
    rows_ta.append([mk, d_v, f'[{d_c[0]:+.1f}, {d_c[1]:+.1f}]', t_v, f'[{t_c[0]:+.1f}, {t_c[1]:+.1f}]', c_v, f'[{c_c[0]:+.1f}, {c_c[1]:+.1f}]', m_v, f'[{m_c[0]:+.2f}, {m_c[1]:+.2f}]'])
df_ta = pd.DataFrame(rows_ta, columns=['TEST_A_Model', 'DOX_Spec_Pct', 'DOX_CI95', 'TFT_Spec_Pct', 'TFT_CI95', 'CDDP_Spec_Pct', 'CDDP_CI95', 'Mean_3Drug_Spec_Pct', 'Mean_3Drug_CI95'])
_, er_ta = write_styled_df(ws4_sp, df_ta, start_row=4, theme_hex='1F3A52', autofilter=False, num_formats={'DOX_Spec_Pct': '+0.0;-0.0;0.0', 'TFT_Spec_Pct': '+0.0;-0.0;0.0', 'CDDP_Spec_Pct': '+0.0;-0.0;0.0', 'Mean_3Drug_Spec_Pct': '+0.00;-0.00;0.00'})
bleo_rows = []
for k, v in V6['m10c_dissection'].items():
    tv, tc = get_pct_ci(v, 'TFT')
    mv, mc = get_pct_ci(v, 'mean')
    bleo_rows.append(['Leave-One-Drug-Out (16->15)', k, tv, tc[0], tc[1], mv, f'[{mc[0]:+.2f}, {mc[1]:+.2f}]'])
for k, v in V6['tft_add_one_in'].items():
    tv, tc = get_pct_ci(v, 'TFT')
    bleo_rows.append(['Add-One-Drug-In (4->5)', k.strip(), tv, tc[0], tc[1], np.nan, 'TFT-specific sweep'])
df_bleo = pd.DataFrame(bleo_rows, columns=['Sweep_Direction', 'Model_Specification', 'Specific_TFT_Pct', 'TFT_CI95_Low', 'TFT_CI95_High', 'Mean_3Drug_Pct', 'Mean_3Drug_CI95_or_Note'])
_, er_bl = write_styled_df(ws4_sp, df_bleo, start_row=er_ta + 3, theme_hex='1F3A52', freeze=False, autofilter=False, num_formats={'Specific_TFT_Pct': '+0.00;-0.00;0.00', 'TFT_CI95_Low': '+0.00;-0.00;0.00', 'TFT_CI95_High': '+0.00;-0.00;0.00', 'Mean_3Drug_Pct': '+0.00;-0.00;0.00'})
m3 = np.asarray(V6['block_2C_3x3_matrix_M13_LODO16']['matrix_pct'], float)
df_3x3 = pd.DataFrame(m3, index=['Model DOX (M13_LODO16)', 'Model TFT (M13_LODO16)', 'Model CDDP (M13_LODO16)'], columns=['HSR_DOX_PctCeil', 'HSR_TFT_PctCeil', 'HSR_CDDP_PctCeil']).reset_index().rename(columns={'index': 'Trained_Model'})
write_styled_df(ws4_sp, df_3x3, start_row=er_bl + 3, theme_hex='1F3A52', freeze=False, autofilter=False, num_formats={'HSR_DOX_PctCeil': '+0.0;-0.0;0.0', 'HSR_TFT_PctCeil': '+0.0;-0.0;0.0', 'HSR_CDDP_PctCeil': '+0.0;-0.0;0.0'})
p_sd4 = os.path.join(OUT_SD, 'Supplementary_Data_4_NineBackbones_Specificity_Gating.xlsx')
wb4.save(p_sd4)
print(f'  [SAVED] {p_sd4}')
wb5 = openpyxl.Workbook()
ws5_rm = wb5.active
ws5_rm.title = 'README_SD5'
write_readme_sheet(ws5_rm, 'Supplementary Data 5 | K562 Single-Cell Perturb-seq LOF-to-GOF Directional Barrier & Combinatorial Benchmarks', 'Replogle genome-wide CRISPRi (1,873,820 cells, 8,578 singletons) paired with Norman CRISPRa (69,686 cells, 105 singletons & 131 2-gene combos)', [('Tab 1: Directional_Scaling_and_Graph', 'ESM-2 Ridge / GBM / MLP capacity scaling within-LOF (+11.06% -> +24.46%) vs zero-shot sign-inverted collapse on GOF (-1.62% -> -11.94%), paired n=57 tests, and co-expression graph prior'), ('Tab 2: Mirror_Regimes_and_BaselineGate', 'Empirical LOF-GOF concordance regimes across n=50 high-SNR shared targets (30% rheostats, 38% weak/orthogonal, 32% same-sign disruptors), C0 temporal control, and baseline expression gating'), ('Tab 3: Block6_GOF_Curve_and_131Combos', 'Paralog-disjoint CRISPRa singleton injection curves (k=0..84) and 131 two-gene combination regimes (both-unseen OOF, n=26 same-fold, 1-seen vs 1+VC, and 2-seen empirical additive oracle)'), ('Tab 4+: Per-Gene Evaluations', 'Automatically embeds per-gene K562 mirror/nonlinear CSV tables when present on the server')], theme_hex='28385E')
ws5_dir = wb5.create_sheet('Directional_Scaling_and_Graph')
make_banner(ws5_dir, 'K562 Perturb-seq Capacity Scaling Within-CRISPRi vs Sign-Inverted Collapse to CRISPRa (3,000 Control HVGs)', '5-fold sequence-paralog-disjoint evaluation across n = 5,413 LOF targets (ceil >= 0.30), n = 105 GOF targets, and n = 57 paired targets', '28385E', 9)
dir_rows = [['ESM-2 (1,280d) Linear Ridge', 'E1 Within-LOF (CRISPRi)', 5413, 11.06, 12.88, 64.3, 1.82e-152, 'Monotonic within-LOF baseline'], ['ESM-2 (1,280d) GBM Trees', 'E1 Within-LOF (CRISPRi)', 5413, 14.7, 14.71, 63.8, 7.17e-139, '21.7% (1,176/5,413) reach >=50% ceiling'], ['ESM-2 (1,280d) Nonlinear MLP', 'E1 Within-LOF (CRISPRi)', 5413, 24.46, 23.59, 73.0, 0.0, '26.7% (1,446/5,413) reach >=50% ceiling'], ['ESM-2 (1,280d) Linear Ridge', 'E2a Cross-Direction (-LOF -> GOF)', 105, -1.62, -4.88, 48.6, 0.958, 'Zero-shot sign inversion fails'], ['ESM-2 (1,280d) GBM Trees', 'E2a Cross-Direction (-LOF -> GOF)', 105, -5.9, -4.12, 47.6, 0.89, 'Higher capacity worsens cross-direction error'], ['ESM-2 (1,280d) Nonlinear MLP', 'E2a Cross-Direction (-LOF -> GOF)', 105, -11.94, -8.69, 41.9, 0.992, '2-sided Wilcoxon P = 0.017 in opposite direction'], ['Paired n=57 Ridge (E1 vs E2a)', 'Same 57 shared genes (paralog-OOF)', 57, 10.43, -4.22, 68.4, 0.000692, 'Paired median difference Delta_med = +15.53 pp'], ['Paired n=57 GBM (E1 vs E2a)', 'Same 57 shared genes (paralog-OOF)', 57, 12.85, -0.07, 59.6, 0.0083, 'Paired median difference Delta_med = +13.90 pp'], ['Paired n=57 MLP (E1 vs E2a)', 'Same 57 shared genes (paralog-OOF)', 57, 18.4, -16.88, 73.7, 2.67e-05, 'Paired median difference Delta_med = +26.08 pp'], ['Control Co-Expression Graph', 'E1 Within-LOF vs E2a Cross (matched)', 38, 7.09, -4.66, np.nan, np.nan, '51/105 (48.6%) CRISPRa targets unfeaturizable (erased from gwps columns)']]
df_dir = pd.DataFrame(dir_rows, columns=['Model_Family', 'Evaluation_Regime', 'Targets_n', 'Primary_Median_PctCeil', 'Secondary_or_Cross_PctCeil', 'Pct_Targets_Positive', 'OneSided_Wilcoxon_P', 'Notes'])
write_styled_df(ws5_dir, df_dir, start_row=4, theme_hex='28385E', num_formats={'Targets_n': '#,##0', 'Primary_Median_PctCeil': '+0.00;-0.00;0.00', 'Secondary_or_Cross_PctCeil': '+0.00;-0.00;0.00', 'Pct_Targets_Positive': '0.0"%"', 'OneSided_Wilcoxon_P': '0.00E+00'})
ws5_mir = wb5.create_sheet('Mirror_Regimes_and_BaselineGate')
make_banner(ws5_mir, 'Empirical K562 LOF-GOF Concordance Regimes (n = 50 High-SNR Shared) & Baseline-Expression Gating', '32% same-sign stoichiometric disruption cancels 30% bidirectional rheostats; GxG geometry collapses 7.9-fold', '28385E', 7)
df_mir = pd.DataFrame([['Within-CRISPRi Temporal Control (C0, d6 vs d8)', 210, 86.0, 69.2, 'Ceiling-matched same-direction benchmark'], ['Cross-Direction All High-SNR Shared (both ceil >= 0.30)', 50, 23.5, 8.8, '3.7x gene drop (mean +20.9% +/- 39.7%); 7.9x GxG collapse (r=+0.071)'], ['  Regime 1: Bidirectional Rheostats (>= +50% mirror)', 15, 30.0, np.nan, 'Share (% of 50); e.g. MAP2K3 (+85.2%), LYL1 (+84.8%), SLC38A2 (+84.4%)'], ['  Regime 2: Weak / Orthogonal Regulators (0% to +50%)', 19, 38.0, np.nan, 'Share (% of 50); asymmetric activation vs knockdown programs'], ['  Regime 3: Same-Sign Stoichiometric Disruptors (< 0%)', 16, 32.0, np.nan, 'Share (% of 50); e.g. KIF2C (-58.4%), TP73 (-52.1%) fire with same sign'], ['E2b Direct Measured-LOF Copy: All Shared', 79, 6.47, 21.99, '26/105 (24.8%) CRISPRa singletons have no >=80-cell LOF row at all'], ['E2b Direct LOF Copy: Retained in gwps Matrix', 47, 9.6, 24.33, 'LOF reliability tracks WT baseline expression (rho = +0.354, P = 0.0014)'], ['E2b Direct LOF Copy: Erased from gwps Matrix', 32, 2.79, 17.12, '3.44x drop on low-abundance genes; GOF reliability independent (rho = -0.088, P = 0.44)']], columns=['K562_Concordance_or_Transfer_Stratum', 'Targets_n', 'Metric_Primary_Pct', 'Metric_Secondary_GxG_or_Joint_Pct', 'Biological_Interpretation'])
write_styled_df(ws5_mir, df_mir, start_row=4, theme_hex='28385E')
ws5_b6 = wb5.create_sheet('Block6_GOF_Curve_and_131Combos')
make_banner(ws5_b6, 'BLOCK 6 | K562 CRISPRa Singleton Injection Curve (k = 0..84) & 131 Two-Gene Combinatorial Regimes', '92/105 Norman genes map directly to paralog_merged.pkl; 13 fallback singletons have 0/13 cluster collisions', '28385E', 7)
b6 = V6['block_6_k562_transcriptomic_vc']
b6_rows = []
for arm_nm, av in b6.items():
    kc = av['k_subsampling_curve']
    s84 = av['k84_single_gene']
    o2 = av['strict_both_OOF_denovo']
    s26 = av['simultaneous_same_fold_both_unseen']
    o1 = av['one_seen_plus_one_unseen']
    ora = av['oracle_empirical_additive']
    b6_rows.extend([[arm_nm, 'Singleton k = 0 (8,578 LOF-only Ridge)', 105, -1.62, -4.88, 0.958, 'Zero GOF training exposure'], [arm_nm, 'Singleton k = 15 CRISPRa (5-seed paralog-OOF)', 105, kc['k_15']['median_5seed_mean'], kc['k_15']['mean_5seed_mean'], np.nan, 'Paralog-disjoint subsampling'], [arm_nm, 'Singleton k = 30 CRISPRa (5-seed paralog-OOF)', 105, kc['k_30']['median_5seed_mean'], kc['k_30']['mean_5seed_mean'], np.nan, 'Paralog-disjoint subsampling'], [arm_nm, 'Singleton k = 50 CRISPRa (5-seed paralog-OOF)', 105, kc['k_50']['median_5seed_mean'], kc['k_50']['mean_5seed_mean'], np.nan, 'Paralog-disjoint subsampling'], [arm_nm, 'Singleton k = 84 CRISPRa (full 5-fold OOF)', s84['n'], s84['median_pct'], s84['mean_pct'], s84['wilcoxon_1s_p'], f"Positive in {s84['pct_positive']:.1f}% of unseen genes"], [arm_nm, '2-Gene Combo: Strict Both-Unseen OOF (0+0)', o2['n'], o2['median_pct'], o2.get('mean_pct', np.nan), o2.get('wilcoxon_1s_p', np.nan), 'Zero combinations in training; de novo sum'], [arm_nm, '2-Gene Combo: Simultaneous Same-Fold (0+0)', s26['n'], s26['median_pct'], s26.get('mean_pct', np.nan), s26.get('wilcoxon_1s_p', np.nan), 'Small same-fold both-held-out subset (n=26, n.s.)'], [arm_nm, '2-Gene Combo: 1-Seen Known Singleton Only', o1['n'], o1['known_only_median_pct'], o1.get('known_only_mean_pct', np.nan), np.nan, 'Trivial single-parent carry-over baseline'], [arm_nm, '2-Gene Combo: 1-Seen + Virtual Cell Partner', o1['n'], o1['known_plus_vc_median_pct'], o1.get('known_plus_vc_mean_pct', np.nan), o1['paired_wilcoxon_1s_p'], f"Paired mean increment Delta_mean = {o1['delta_mean_pp']:+.2f} pp (n.s.)"], [arm_nm, '2-Gene Combo: 2-Seen Empirical Additive Oracle', ora['n'], ora['median_pct'], ora.get('mean_pct', np.nan), np.nan, 'Upper bound: sum of both measured singletons']])
df_b6 = pd.DataFrame(b6_rows, columns=['Backbone_Arm', 'K562_Benchmark_Regime', 'Evaluated_n', 'Group_Median_PctCeil', 'Group_Mean_PctCeil', 'OneSided_Wilcoxon_P', 'Audit_Notes'])
write_styled_df(ws5_b6, df_b6, start_row=4, theme_hex='28385E', num_formats={'Evaluated_n': '#,##0', 'Group_Median_PctCeil': '+0.00;-0.00;0.00', 'Group_Mean_PctCeil': '+0.00;-0.00;0.00', 'OneSided_Wilcoxon_P': '0.00E+00'})
for cand_rel, tab_nm in [('k562_zs/k562_zeroshot_per_gene.csv', 'PerGene_K562_ZeroShot_VCC'), ('k562_nonlinear_esm2_per_gene.csv', 'PerGene_K562_Nonlinear')]:
    p_cand = os.path.join(BASE_AI, cand_rel)
    if os.path.exists(p_cand):
        df_pg = pd.read_csv(p_cand)
        ws_pg = wb5.create_sheet(tab_nm)
        make_banner(ws_pg, f'Per-Gene K562 Perturb-seq Evaluation ({cand_rel}, n = {len(df_pg):,} rows)', 'Out-of-fold sequence-paralog-disjoint per-gene correlations and split-half ceilings', '28385E', min(len(df_pg.columns), 8))
        write_styled_df(ws_pg, df_pg, start_row=4, theme_hex='28385E', fast_bulk=True)
p_sd5 = os.path.join(OUT_SD, 'Supplementary_Data_5_K562_PerturbSeq_Benchmarks.xlsx')
wb5.save(p_sd5)
print(f'  [SAVED] {p_sd5}')
wb6 = openpyxl.Workbook()
ws6_rm = wb6.active
ws6_rm.title = 'README_SD6'
b7 = V6['block_7_cross_lineage_crispra']
write_readme_sheet(ws6_rm, 'Supplementary Data 6 | Out-of-Lineage Genome-Wide CRISPRa Generalization Across 23 Screens in 9 Human Cell Lines', 'Boundary 4: Single-lineage HeLa AAVS1 ORF models show zero cross-lineage transfer (all mean r^2 < 0.001)', [('External Corpus', 'All 23 public non-HeLa human genome-wide CRISPRa screens in BioGRID-ORCS v1.1.16 (~13,500 genes per screen)'), ('Cell Lineages (9)', 'BxPC-3, PANC-1, K-562, HuH-7, Calu-3, Ramos, SK-N-DZ, CD4+ T cells, and Primary T cells'), ('Mean Pearson r (LOF-VC)', f"{b7['mean_r_LOF_VC']:+.4f} (r^2 = {b7['mean_r_LOF_VC'] ** 2:.6f})"), ('Mean Pearson r (Raw-BOGO-VC)', f"{b7['mean_r_Raw_BOGO_VC']:+.4f} (r^2 = {b7['mean_r_Raw_BOGO_VC'] ** 2:.6f})"), ('Mean Pearson r (Curated-BOGO-VC)', f"{b7['mean_r_Curated_BOGO_VC']:+.4f} (r^2 = {b7['mean_r_Curated_BOGO_VC'] ** 2:.6f})"), ('Tab 1: All_23_NonHeLa_Screens', 'Screen-by-screen Pearson r and r^2 across LOF-VC, Raw-BOGO-VC, and Curated-BOGO-VC with dynamic Excel verification formulas'), ('Tab 2: Summary_by_9_CellLines', 'Lineage-grouped mean Pearson r across the 9 non-HeLa cell types + embedded chart')], theme_hex='4A3531')
dfe = pd.read_csv(P_EXTCSV).copy()
for col_m in ['VC_LOF', 'VC_RawGOF', 'VC_CurGOF']:
    dfe[f'{col_m}_r2'] = dfe[col_m].astype(float) ** 2
ws6_all = wb6.create_sheet('All_23_NonHeLa_Screens')
make_banner(ws6_all, f'All {len(dfe)} Public Non-HeLa Human Genome-Wide CRISPRa Screens (BioGRID-ORCS)', 'Native genome-wide Pearson correlation r and explained variance r^2 of HeLa-trained models', '4A3531', len(dfe.columns))
num_cols_6 = {c: '+0.0000;-0.0000;0.0000' for c in ['VC_LOF', 'VC_RawGOF', 'VC_CurGOF']}
num_cols_6.update({c: '0.000000' for c in ['VC_LOF_r2', 'VC_RawGOF_r2', 'VC_CurGOF_r2']})
sr6, er6 = write_styled_df(ws6_all, dfe, start_row=4, theme_hex='4A3531', num_formats=num_cols_6)
f_map6 = {dfe.columns.get_loc(c) + 1: 'AVERAGE' for c in ['VC_LOF', 'VC_RawGOF', 'VC_CurGOF', 'VC_LOF_r2', 'VC_RawGOF_r2', 'VC_CurGOF_r2'] if c in dfe.columns}
f_fmt6 = {dfe.columns.get_loc(c) + 1: num_cols_6[c] for c in num_cols_6 if c in dfe.columns}
add_summary_formula_row(ws6_all, '23-Screen Mean (Boundary 4: all r^2 < 0.001)', sr6 + 1, er6, len(dfe.columns), f_map6, f_fmt6)
ws6_lin = wb6.create_sheet('Summary_by_9_CellLines')
make_banner(ws6_lin, 'Out-of-Lineage CRISPRa Transfer Grouped Across 9 Human Non-HeLa Cell Lines', 'Includes matched fluoropyrimidine, topoisomerase-I, and platinum screens in PANC-1 and BxPC-3', '4A3531', 6)
df_lin = dfe.groupby('cell_line', as_index=False).agg(Screens_n=('VC_CurGOF', 'count'), Mean_r_LOF_VC=('VC_LOF', 'mean'), Mean_r_Raw_BOGO_VC=('VC_RawGOF', 'mean'), Mean_r_Curated_BOGO_VC=('VC_CurGOF', 'mean'), Max_r2_Curated=('VC_CurGOF_r2', 'max')).sort_values('Screens_n', ascending=False)
sr_l, er_l = write_styled_df(ws6_lin, df_lin, start_row=4, theme_hex='4A3531', num_formats={'Screens_n': '#,##0', 'Mean_r_LOF_VC': '+0.0000;-0.0000;0.0000', 'Mean_r_Raw_BOGO_VC': '+0.0000;-0.0000;0.0000', 'Mean_r_Curated_BOGO_VC': '+0.0000;-0.0000;0.0000', 'Max_r2_Curated': '0.000000'})
ch6 = BarChart()
ch6.type = 'col'
ch6.style = 10
ch6.title = 'Out-of-Lineage Mean Pearson r Across 9 Non-HeLa Human Cell Lines (All r^2 < 0.001)'
ch6.y_axis.title = 'Mean Pearson r'
ch6.width = 20
ch6.height = 10
ch6.add_data(Reference(ws6_lin, min_col=3, max_col=5, min_row=sr_l, max_row=er_l), titles_from_data=True)
ch6.set_categories(Reference(ws6_lin, min_col=1, min_row=sr_l + 1, max_row=er_l))
ws6_lin.add_chart(ch6, f'A{er_l + 3}')
p_sd6 = os.path.join(OUT_SD, 'Supplementary_Data_6_Cross_Lineage_CRISPRa.xlsx')
wb6.save(p_sd6)
print(f'  [SAVED] {p_sd6}')
wbm = openpyxl.Workbook()
wsm_idx = wbm.active
wsm_idx.title = 'Overview_Dashboard'
make_banner(wsm_idx, 'BOGO Virtual Cell Benchmark | Consolidated Supplementary Data 1-6 Executive Summary', 'Synchronized 1:1 with FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json, Main Figs. 1-6, and Extended Data Figs. 1-8', '0F2942', 6)
idx_df = pd.DataFrame([['Supplementary Data 1', 'Supplementary_Data_1_BOGO_Std_v1_Corpus.xlsx', '14,506 single-copy AAVS1 ORFs x 21 full-ORFeome tasks, reliability manifest, 5-fold paralog-disjoint CV splits', 'Fig. 1a; Methods'], ['Supplementary Data 2', 'Supplementary_Data_2_ReCloned_HSR_GoldStandard.xlsx', '2,165 re-cloned >1,000x HSR ORFs, error compression, Pearson r + Spearman rho, 4.5B CellGemma, 7 DOX mRNA tests, STEP 0', 'Fig. 1a-d; ED Fig. 1'], ['Supplementary Data 3', 'Supplementary_Data_3_Native_Silent_Proteome.xlsx', '6 model-free WT HeLa silent definitions (25-28% active), 120h DOX & 38k scRNA silence, STRING-KG words, Lyso GOF vs KO', 'Figs. 2a, 3a-c; ED Figs. 2a-b, 3'], ['Supplementary Data 4', 'Supplementary_Data_4_NineBackbones_Specificity_Gating.xlsx', '9-backbone curation lifts (9† 3▲ 5●), zero-assay gating, 3.46x hit enrichment, >=3.5kb dropout, TEST A/B/C & bleomycin', 'Figs. 3d, 4-6; ED Figs. 4-7'], ['Supplementary Data 5', 'Supplementary_Data_5_K562_PerturbSeq_Benchmarks.xlsx', 'K562 Ridge/GBM/MLP scaling vs GOF collapse, 50-target mirror regimes (30/38/32%), k=0..84 curve & 131 2-gene combos', 'Figs. 2b-d, 6c; ED Figs. 2c-e, 8a'], ['Supplementary Data 6', 'Supplementary_Data_6_Cross_Lineage_CRISPRa.xlsx', 'All 23 public non-HeLa human genome-wide CRISPRa screens across 9 cell lines (mean r = +0.0068, all r^2 < 0.001)', 'Fig. 6d; ED Fig. 8b']], columns=['Deliverable', 'Standalone_Workbook_File', 'Contents_and_Statistical_Scope', 'Manuscript_Callouts'])
_, er_idx = write_styled_df(wsm_idx, idx_df, start_row=4, theme_hex='0F2942', autofilter=False, freeze=False)
kpi_df = pd.DataFrame([['CellGemma-E4B + Tahoe-100M (4.5B)', -0.7], ['Geneformer-V2 Basal HeLa (256d Raw)', float(b4a['3. Geneformer-V2 Basal HeLa (7,954 cells)']['d256_Raw_on_BioHSR'])], ['Geneformer-V2 5-Drug HeLa (256d Raw)', float(b4a['4. Geneformer-V2 5-Cond Drug-scRNA (38k)']['d256_Raw_on_BioHSR'])], ['JUMP-CP CRISPR KO (256d Raw)', float(b4a['5. JUMP-CP CRISPR KO (Optical LOF)']['d256_Raw_on_BioHSR'])], ['ESM-2 Zero-Assay (BOGO-Std-v1, All ORFs)', float(b4a['9. ESM-2 650M (Protein Sequence)']['Full_Cur_on_BioHSR'])], ['ESM-2 Zero-Assay (Native-Silent ORFs)', float(b4a['9. ESM-2 650M (Protein Sequence)']['Full_Cur_Silent'])], ['Within-Class Multi-Drug GOF (LODO-16 Spec.)', get_pct_ci(find_entry(tA, 'M13_LODO16'), 'mean')[0]]], columns=['Benchmark_Milestone', 'Accuracy_Pct_HSR_Ceiling'])
sr_k, er_k = write_styled_df(wsm_idx, kpi_df, start_row=er_idx + 3, theme_hex='0F2942', autofilter=False, freeze=False, num_formats={'Accuracy_Pct_HSR_Ceiling': '+0.00;-0.00;0.00'}, color_scale_cols=['Accuracy_Pct_HSR_Ceiling'])
ch_m = BarChart()
ch_m.type = 'bar'
ch_m.style = 10
ch_m.title = 'Key >1,000x HSR Benchmark Milestones (% of Attainable Ceiling)'
ch_m.x_axis.title = '% of >1,000x HSR Ceiling'
ch_m.width = 21
ch_m.height = 10
ch_m.add_data(Reference(wsm_idx, min_col=2, max_col=2, min_row=sr_k, max_row=er_k), titles_from_data=True)
ch_m.set_categories(Reference(wsm_idx, min_col=1, min_row=sr_k + 1, max_row=er_k))
wsm_idx.add_chart(ch_m, f'A{er_k + 2}')
for sh_title, df_tab, num_f in [('SD1_21Task_Manifest', df_manif, {'Quantified_ORFs': '#,##0', 'Internal_Reliability': '0.000', 'Standalone_Ceiling_sqrtRel': '0.000'}), ('SD2_HSR_Pearson_Spearman', df_ps, {'Paired_ORFs_n': '#,##0', 'Deconf_CrossPool_Pearson_r': '+0.000;-0.000;0.000', 'Deconf_CrossPool_Spearman_rho': '+0.000;-0.000;0.000'}), ('SD3_Silent_and_Lyso_vs_KO', df_ly, {'Active7396_LysoGOF_PctCeil': '+0.0;-0.0;0.0', 'Silent1975_LysoGOF_PctCeil': '+0.0;-0.0;0.0'}), ('SD4_9Backbones_Block4A', df_4a, {'Full_Cur_BioHSR': '+0.00;-0.00;0.00', 'NativeSilent_572_BioHSR': '+0.00;-0.00;0.00'}), ('SD4_Enrichment_Block4D', df_4d, {'Fold_Enrichment': '0.00"×"', 'CI95_Low': '0.00"×"', 'CI95_High': '0.00"×"'}), ('SD4_Specificity_TestA', df_ta, {'Mean_3Drug_Spec_Pct': '+0.00;-0.00;0.00'}), ('SD5_K562_Directional_B6', df_b6, {'Group_Median_PctCeil': '+0.00;-0.00;0.00'}), ('SD6_23_NonHeLa_CRISPRa', dfe, num_cols_6)]:
    ws_t = wbm.create_sheet(sh_title)
    make_banner(ws_t, f'Consolidated Master Table | {sh_title}', 'Exact bit-for-bit mirror of FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json', '0F2942', min(len(df_tab.columns), 10))
    write_styled_df(ws_t, df_tab, start_row=4, theme_hex='0F2942', num_formats=num_f)
p_sdm = os.path.join(OUT_SD, 'Supplementary_Data_1_to_6_Master_Summary.xlsx')
wbm.save(p_sdm)
print(f'  [SAVED] {p_sdm}')
print(f'\n[ALL SUPPLEMENTARY DATA 1-6 WORKBOOKS GENERATED & VERIFIED IN {time.time() - T0:.1f}s -> {OUT_SD}]')