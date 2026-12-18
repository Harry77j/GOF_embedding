# Categorized Precomputed Foundation-Model Embeddings & Lookup Maps (`v0.1`)

All precomputed representations aligned to BOGO-Std-v1 (`14,506` single-copy human ORFs) and K562 Perturb-seq targets:

- **`01_protein_sequence/`**: `esm2_emb.npz` (ESM-2 650M, 1,280d across human ORFeome), `k562_esm2_canonical.npz` (K562 Perturb-seq targets).
- **`02_knowledge_and_literature/`**: `genept_emb.npz` (GenePT 1,536d literature embeddings), `string_kg_256d_emb.npz` & `kg_sentences.json` (STRING v12.0 + Wikipedia descriptions for strict outer-fold TF-IDF + TruncatedSVD).
- **`03_transcriptomic_virtual_cells/`**: `cellgemma_gene_tokens.npz` (+ generative summaries), `geneformer_emb.npz` (95M-cell static pan-tissue prior), and `hela_ctx_*.npz` (untreated 7,954-cell & 5-condition 38,139-cell drug-stressed HeLa scRNA-seq Geneformer-V2).
- **`04_optical_morphology_jump_cp/`**: Harmony-corrected JUMP-CP CRISPR KO (`jump_crispr_*`) and U-2 OS lentiviral ORF (`jump_orf_*`) Cell Painting profiles & split-half reliability arrays.
- **`05_gene_id_and_paralog_maps/`**: `alias_map.pkl` (HGNC alias lookup), `paralog_merged.pkl` (>=30% sequence-identity paralog cluster graph; 13,528 clusters in BOGO-Std-v1), `bogo.pkl` (primary clone index).
