# BOGO-Std-v1 Analysis Pipeline, Standardized Corpus & Precomputed Embeddings

Codebase, standardized benchmark corpus, and precomputed nine-backbone foundation-model embeddings for **BOGO-Std-v1**.

## Corpus Denominator Summary
- **Total quality-filtered single-copy ORFs (`BOGO-Std-v1`)**: `14,506` ORFs across `21` full-ORFeome tasks (`247,261 / 247,261` finite gene-task cells retained).
- **Sequence-paralog-disjoint 5-fold CV assignment (`fold_5cv`)**: `14,506 / 14,506` ORFs assigned across `13,528` unique paralog clusters within the corpus (`16,836` clusters across all `18,388` hORFeome entries).
- **ORFs with all four plasmid/IRES-mCherry silencing covariates non-missing**: `13,219` ORFs.
- **Independently cherry-picked and re-cloned >1,000x HSR gold standard**: `2,165` 1:1 matched single-copy ORFs across four phenotypes.

## Repository Contents
- **`analysis_pipeline/`**: End-to-end corpus standardization (`build_and_benchmark_gof_corpus.py`), strict zero-leakage outer-fold PCA/TF-IDF+SVD projection, within-fold four-covariate construct de-confounding, batch-disjoint 21-task Ridge teacher distillation, bounded Softmax MoE gating, and 20,000-draw Phipson-Smyth finite-sample paralog-cluster bootstrap inference (`run_v7_strict_infold_20k.py`), generative 4.5B CellGemma-E4B + Tahoe-100M and contextualized Geneformer-V2 inference (`run_cellgemma_tahoe_gpu.py`, `run_cellgemma_fixed.py`, `hela_contextual_v2.py`), symmetric pure drug-specificity dissections (`run_spotcheck_dox_mrna_and_lomo.py`), K562 Perturb-seq directional and combinatorial evaluations (`k562_gate_v3_fixed.py`, `k562_c0_matched.py`), and sensitivity audits (`run_nm_reviewer_sensitivity_5in1.py`, `check_server_audit1.py`).
- **`bogo_standardized_corpus/`**: Standardized `14,506 x 21` corpus (`.parquet` / `.pkl`), task reliability manifest (`BOGO_Task_Manifest_v1.csv`), locked strict outer-fold evaluation summary (`FROZEN_MASTER_LOCK_v7_STRICT_INFOLD_20K.json`), and cross-lineage CRISPRa transfer summary (`External_MultiPlatform_GOF_Transfer.csv`).
- **`embeddings/`**: Precomputed nine-backbone embedding matrices, sequence-paralog clusters, and HGNC alias mappings.
- **`INPUT_MANIFEST.md`, `requirements.txt`, `requirements_pinned.txt`, & `LICENSE`**: External public dataset download manifest, core and pinned Python environment specifications, and MIT License.
