# Precomputed Nine-Backbone Embedding Matrices (BOGO-Std-v1)

All nine foundation-model representations evaluated in the manuscript (Supplementary Data 4):

1. **CellGemma-E4B dedicated gene tokens (2,560d)**: `cellgemma_gene_tokens.npz` (with context-entry diagnostics in `cellgemma_context_entry.json` and `cellgemma_table_summary.json`)
2. **Geneformer-V2 Static (316M, 1,152d)**: `geneformer_emb.npz`
3. **Geneformer-V2 Basal HeLa scRNA-seq (7,954 DMSO cells, 1,152d)**: `hela_ctx_emb.npz`
4. **Geneformer-V2 5-Condition Drug-Stressed HeLa scRNA-seq (38,139 cells, 1,152d)**: pooled across `hela_ctx_emb.npz` (DMSO), `hela_ctx_CDDP.npz`, `hela_ctx_PTX.npz`, `hela_ctx_TFT.npz`, and `hela_ctx_DOX.npz`
5. **JUMP-CP CRISPR KO Optical LOF (Harmony-corrected, 259d)**: `jump_crispr_v10a_harmony_bogo.npz`
6. **JUMP-CP Lentiviral ORF Optical GOF (722d)**: `jump_orf_v10a_featselect_bogo.npz` and `jump_orf_v10a_harmony_bogo.npz`
7. **STRING / Wikipedia Knowledge-Graph (256d TF-IDF + SVD)**: `string_kg_256d_emb.npz`
8. **GenePT Biomedical Literature (text-embedding-ada-002, 1,536d)**: `genept_emb.npz`
9. **ESM-2 650M Protein Sequence (UR50D 33-layer, 1,280d)**: `esm2_emb.npz` (HeLa ORFeome) and `k562_esm2_canonical.npz` (K562 Perturb-seq)

Auxiliary mapping files: `paralog_merged.pkl` (sequence-paralog cluster closure) and `alias_map.pkl` (HGNC symbol rescue).
