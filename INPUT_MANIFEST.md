# External Public Input Manifest for Full Re-Execution

All BOGO-Std-v1 standardized matrices (`BOGO_FullORFeome_Standardized_Corpus_v1.parquet`) and locked out-of-fold evaluation results (`FROZEN_MASTER_LOCK_v8_STRICT_INFOLD_PERM20K.json`) are bundled in `bogo_standardized_corpus/`, and precomputed 9-backbone embedding matrices are archived at https://github.com/Harry77j/GOF_embedding and https://doi.org/10.5281/zenodo.25322277.

Scripts that re-process raw external public perturbation atlases use the following publicly downloadable files:

1. **Replogle et al. (2022) K562 Genome-Wide CRISPRi Perturb-seq (`ReplogleWeissman2022_K562_gwps.h5ad`)**:
   - Figshare: https://doi.org/10.25452/figshare.plus.20029387 / scPerturb Zenodo: https://zenodo.org/records/7041849
2. **Norman et al. (2019) K562 CRISPRa Single- and Two-Gene Perturb-seq (`NormanWeissman2019_filtered.h5ad`)**:
   - NCBI GEO: `GSE133344` / scPerturb Zenodo: https://zenodo.org/records/7041849
3. **CellGemma-E4B Checkpoint, Tahoe-100M Decoder & STRING/Wikipedia Knowledge-Graph (`kg_sentences.json`)**:
   - Hugging Face: https://huggingface.co/google/cellgemma-e4b
4. **JUMP-CP v1.0a CRISPR KO & Lentiviral ORF Profiles / PERISCOPE HeLa Optical CRISPR KO Atlas**:
   - Cell Painting Gallery: `s3://cellpainting-gallery/cpg0016-jump/` and https://github.com/broadinstitute/periscope
5. **BioGRID-ORCS v1.1.16 Human CRISPRa Screens (23 Non-HeLa Screens)**:
   - BioGRID-ORCS: https://orcs.thebiogrid.org/
