# BOGO-Std-v1 Analysis Pipeline, Standardized Corpus & Precomputed Embeddings

Codebase, standardized benchmark corpus, and precomputed nine-backbone foundation-model embeddings for **BOGO-Std-v1**.

## Repository Contents
- **analysis_pipeline/**: End-to-end corpus standardization (build_and_benchmark_gof_corpus.py), zero-leakage within-fold four-covariate construct residualization and batch-disjoint 21-task Ridge teacher distillation (run_frozen_master_lock.py, run_frozen_v5_serialize_blocks3to7.py, run_v6_cis.py), bounded Softmax MoE gating (run_unified_vc_gating_and_6bc.py), CellGemma-E4B + Tahoe-100M and contextualized Geneformer-V2 inference (run_cellgemma_tahoe_gpu.py, run_cellgemma_fixed.py, hela_contextual_v2.py), bulk mRNA-seq & drug-specificity dissections (run_spotcheck_dox_mrna_and_lomo.py), K562 Perturb-seq directional and combinatorial evaluations (k562_gate_v3_fixed.py, k562_c0_matched.py), and sensitivity audits (run_nm_reviewer_sensitivity_5in1.py, check_server_audit1.py).
- **bogo_standardized_corpus/**: Standardized 14,506-ORF x 21-task BOGO-Std-v1 corpus (.parquet / .pkl), task reliability manifest (BOGO_Task_Manifest_v1.csv), locked out-of-fold evaluation summary (FROZEN_MASTER_LOCK_v6_COMPLETE.json), and cross-lineage CRISPRa transfer summary (External_MultiPlatform_GOF_Transfer.csv).
- **embeddings/**: Precomputed nine-backbone embedding matrices and paralog/alias mapping tables (see embeddings/README.md for backbone mapping).
- **requirements_pinned.txt**, **requirements.txt**, & **LICENSE**: Pinned Python environment specification and MIT License.
