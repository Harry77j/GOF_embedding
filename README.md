# GOF_embedding — BOGO-Std-v1 Benchmark & Post-Training Suite (`v0.1`)

Official standardized corpus, categorized 9-backbone embeddings, strict outer-fold zero-leakage post-training pipeline, and 20,000-draw paralog-cluster permutation inference engine for:
**"Single-copy gain-of-function benchmarks separate host-contextual virtual cells from host-independent priors"**

- **GitHub Repository**: https://github.com/Harry77j/GOF_embedding (release `v0.1`)
- **Zenodo Permanent Archive**: https://doi.org/10.5281/zenodo.25322277

## Repository Layout
```text
GOF_embedding/
├── bogo_standardized_corpus/                        # Standardized 14,506-ORF x 21-task corpus (.parquet), manifests & locked OOF JSON
├── embeddings/                                      # Categorized precomputed 9-backbone representations & paralog maps
│   ├── 01_protein_sequence/                         # ESM-2 (650M, 1,280d) for BOGO-Std-v1 & K562 Perturb-seq
│   ├── 02_knowledge_and_literature/                 # GenePT (1,536d) & STRING v12.0 + Wikipedia descriptions
│   ├── 03_transcriptomic_virtual_cells/             # CellGemma-E4B (4.5B), static Geneformer-V2 & 5-cond HeLa scRNA-seq Geneformer-V2
│   ├── 04_optical_morphology_jump_cp/               # JUMP-CP CRISPR KO & U-2 OS lentiviral ORF Cell Painting profiles
│   └── 05_gene_id_and_paralog_maps/                 # HGNC alias dictionary & >=30% sequence-identity paralog cluster graph
└── scripts/                                         # Numbered end-to-end benchmark & statistical audit scripts
    ├── bogo_perm_stats.py                           # 20,000-draw cluster-bootstrap (95% CI) & null-permutation (P-value) engine
    ├── 01_build_standardized_corpus.py              # Reconstructs 14,506 x 21 corpus & variance-component reliability ceilings
    ├── 02_run_strict_infold_9backbone_benchmark.py  # Strict outer-fold 9-backbone post-training, Softmax MoE, hit enrichment & K562
    ├── 03_eval_drug_specificity_lodo_lomo.py        # LODO vs LOMO pure drug-specificity & 3x3 mechanism-transfer benchmark
    ├── 04_eval_drug_specificity_lyso_symmetric.py   # Symmetric LysoTracker + proliferation residualized specificity benchmark
    ├── 05_dissect_bleomycin_tft_transfer.py         # Leave-one-out & add-one-in dissection of bleomycin-dependent TFT transfer
    ├── 06_extract_hela_5cond_geneformer_emb.py      # 38,139-cell 5-condition HeLa scRNA-seq Geneformer-V2 embedding extraction
    ├── 07_run_cellgemma_tahoe_generative.py         # End-to-end 4.5B CellGemma-E4B + Tahoe-100M generative inference
    ├── 08_audit_cellgemma_token_collisions.py       # CellGemma-E4B 128-gene subword-token collision ablation
    ├── 09_eval_k562_lof_to_gof_directionality.py    # K562 CRISPRi -> CRISPRa scaling (Ridge/GBM/MLP) & mirror concordance
    ├── 10_eval_k562_coexpression_baseline.py        # Control co-expression graph prior & temporal CRISPRi benchmark
    ├── 11_eval_dox_mrnaseq_reactive_contrasts.py    # 24 h / 120 h doxorubicin bulk mRNA-seq vs >1,000x Bio HSR survival
    ├── 12_run_sensitivity_and_covariate_audits.py   # Task-family ablation, 0-to-4 covariate sweep & K562 leave-pair-out audits
    └── 13_audit_hsr_ceiling_uncertainty.py          # Complete-case >1,000x HSR ceiling bootstrap CIs & replicate-drop jackknife
```

## Methodological & Statistical Guarantees
1. **Strict Outer-Fold Isolation & Fail-Closed Guard**: Every `StandardScaler + PCA(256)` projection (55 outer-fold fits) and `TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True) + TruncatedSVD(256)` projection across the 13,852 HGNC-alias-matched STRING/Wikipedia descriptions (5 outer-fold fits) is fitted exclusively on outer training-fold rows (`tr`) and applied out-of-sample to held-out sequence-paralog-disjoint test folds (`te`), with SHA-256 per-fold ORF-ID hashes and a fail-closed `RuntimeError` prohibiting static global SVD fallback.
2. **Separation of Cluster-Bootstrap 95% CIs and Cluster-Preserving Null-Permutation P-Values**: All 95% CIs use `B = 20,000` sequence-paralog-cluster bootstrap resamples, whereas all hypothesis-test P-values use `B = 20,000` paralog-cluster-preserving null permutations calibrated by the exact Phipson-Smyth formula `P = (k + 1) / (B + 1)` (minimum attainable `P = 0.00005`), including bipartite parent-cluster node permutations for overlapping K562 two-gene combinations (`n = 131`) and dyadic Rademacher sign-flip permutations for simultaneous holdouts (`n = 26`).
3. **Explicit Corpus Denominators**: `14,506` quality-filtered single-copy ORFs (`14,506 / 14,506` fold-assigned across `13,528` paralog clusters; `13,219` complete 4-covariate ORFs; `247,261 / 247,261` [100.0%] finite gene-task cells retained; `2,165` matched independently re-cloned >1,000x HSR ORFs).

## End-to-End Execution Order
```bash
# Step 1 (optional if starting from bundled .parquet corpus): Rebuild standardized corpus & reliability ceilings
python3 scripts/01_build_standardized_corpus.py

# Step 2: Pure drug-specificity & bleomycin leave-one-out / add-one-in dissections
python3 scripts/03_eval_drug_specificity_lodo_lomo.py
python3 scripts/04_eval_drug_specificity_lyso_symmetric.py
python3 scripts/05_dissect_bleomycin_tft_transfer.py

# Step 3: Strict outer-fold 9-backbone post-training, Softmax MoE gating, hit enrichment & K562/BioGRID benchmarks
python3 scripts/02_run_strict_infold_9backbone_benchmark.py

# Step 4: Pre-submission sensitivity, covariate & HSR ceiling-uncertainty audits
python3 scripts/12_run_sensitivity_and_covariate_audits.py
python3 scripts/13_audit_hsr_ceiling_uncertainty.py
```
