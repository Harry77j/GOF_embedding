# BOGO-Std-v1 Reproducibility & Benchmark Suite (v0.3 Strict In-Fold + 20K Permutation Lock)

Official analysis pipeline, strict outer-fold zero-leakage post-training engine, cluster-permutation inference module, and figure/table builders for:
**"Single-copy gain-of-function benchmarks separate host-contextual virtual cells from host-independent priors"**

- **GitHub Repository**: https://github.com/Harry77j/GOF_embedding
- **Zenodo Permanent Archive**: https://doi.org/10.5281/zenodo.25322277

## Methodological & Statistical Guarantees (`FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json`)
1. **Strict Outer-Fold Isolation & Fail-Closed Guard**: Every `StandardScaler + PCA(256)` projection (55 outer-fold fits) and `TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True) + TruncatedSVD(256)` projection across the 13,852 HGNC-alias-matched STRING/Wikipedia descriptions (5 outer-fold fits) is fitted exclusively on outer training-fold rows (`tr`) and applied out-of-sample to held-out sequence-paralog-disjoint test folds (`te`), with SHA-256 per-fold ORF-ID audit hashes and a strict fail-closed `RuntimeError` prohibiting any static global SVD fallback.
2. **Separation of Cluster-Bootstrap 95% CIs and Cluster-Preserving Null-Permutation P-Values**: All 95% confidence intervals are estimated from `B = 20,000` sequence-paralog-cluster bootstrap resamples (`boot_tail_prob` logged separately as descriptive metadata), whereas all hypothesis-test P-values are computed from `B = 20,000` paralog-cluster-preserving null permutations calibrated via the exact Phipson-Smyth finite-sample formula `P = (k + 1) / (B + 1)` (minimum attainable `P = 0.00005`; zero `P == 0.0` entries), including bipartite parent-cluster node permutations for overlapping K562 two-gene combinations (`n = 131`) and dyadic Rademacher sign-flip permutations for simultaneous holdouts (`n = 26`).
3. **Explicit Corpus Denominators**: `14,506` quality-filtered single-copy ORFs (`14,506 / 14,506` fold-assigned across `13,528` paralog clusters; `13,219` complete 4-covariate ORFs; `247,261 / 247,261` [100.0%] finite gene-task cells retained; `2,165` matched independently re-cloned >1,000x HSR ORFs).

## End-to-End 6-Step Reproduction Order (From Raw Inputs to Final Figures & Tables)
1. **Acquire External Public Atlases & Precomputed 9-Backbone Embeddings**:
   Download external public Perturb-seq/JUMP-CP/BioGRID inputs listed in `INPUT_MANIFEST.md` and the archived 9-backbone embedding matrices from Zenodo (`https://doi.org/10.5281/zenodo.25322277`). Note: `run_v8_strict_infold_perm20k.py` automatically loads the bundled `bogo_standardized_corpus/BOGO_FullORFeome_Standardized_Corpus_v1.parquet` if `.pkl` is absent.
2. **Assemble Standardized Corpus & Variance-Component Reliability Ceilings** *(optional if starting from bundled `.parquet`)*:
   ```bash
   python3 analysis_pipeline/build_and_benchmark_gof_corpus.py
   ```
3. **Verify Sequence-Paralog Clustering (13,528 Clusters Across 5 Balanced GroupKFold Splits) & Block-2 Drug-Specificity Sweeps**:
   ```bash
   python3 analysis_pipeline/run_frozen_block2_patch_and_verify.py
   python3 analysis_pipeline/run_frozen_testA_lyso_symmetric_final.py
   python3 analysis_pipeline/run_frozen_m10c_tft_dissection.py
   ```
4. **Run Strict Outer-Fold 9-Backbone Post-Training, Softmax MoE Gating & K562/BioGRID Benchmarks**:
   ```bash
   python3 analysis_pipeline/run_v8_strict_infold_perm20k.py
   ```
5. **Run Pre-Submission Reviewer Sensitivity & Ceiling-Uncertainty Audits (Supplementary Data 7)**:
   ```bash
   python3 analysis_pipeline/run_nm_reviewer_sensitivity_5in1.py
   ```
6. **Deterministically Render Main Figures 1-6, Extended Data Figures 1-8 & Supplementary Data 1-7**:
   ```bash
   python3 figures_and_tables_builders/generate_main_figures_1_to_6_v13_nm120mm_ci95.py
   python3 figures_and_tables_builders/generate_extended_data_figures_1_to_8_v13_nm120mm_ci95.py
   python3 figures_and_tables_builders/generate_supplementary_data_1_to_6_v13.py
   python3 figures_and_tables_builders/build_supplementary_data_7_v13_complete.py
   ```
