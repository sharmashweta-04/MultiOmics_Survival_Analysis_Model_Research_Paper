# Data Provenance

## `data/brca_tcga_pancan_real_survival.csv`

- **Provenance status:** **verified** against cBioPortal study `brca_tcga_pan_can_atlas_2018` (`github.com/cBioPortal/datahub`, downloaded from `https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/brca_tcga_pan_can_atlas_2018/data_clinical_sample.txt`, 1,084 samples): **852 / 852 (100.00%)** of the `"Unnamed: 0"` sample IDs match `SAMPLE_ID` exactly.
- **Download date:** downloaded on or before 2026-07-26 (first commit `7c0f7c1`).
- **Cohort & columns:** `N = 852`, `119` observed `vital.status == 1` events, `1,918` columns (`rs_` RNA: `604`, `cn_` copy number: `860`, `mu_` mutation: `249`, `pp_` protein: `198`; plus `Unnamed: 0`, `vital.status`, `time`, and 4 clinical columns).
- **Clinical column renames (`clinical_rename` in `configs/default_config.yaml`):** `PR.Status` → `age`, `ER.Status` → `pam50_subtype`, `HER2.Final.Status` → `stage`, `histological.type` → `t_stage`.
- **Modality data types (inferred from values):** normalized RNA (`rs_`, min `-728.237`, max `13.1819`), continuous CN (`cn_`), binary somatic mutations (`mu_`), and RPPA protein (`pp_`).
- **Mutation column diagnosis & rebuild (2026-12-22):** In the originally shipped CSV (`data/brca_tcga_pancan_real_survival_OLD.csv`), the 249 `mu_` columns were nearly empty (max gene frequency `0.23%`, `142/249` all-zero columns, `8/852` = `0.94%` patients with ≥ 1 mutation). Using official `data_mutations.txt` from study `brca_tcga_pan_can_atlas_2018` (downloaded 2026-12-22 via the cBioPortal datahub Git-LFS endpoint `https://nsssw8k94d.execute-api.us-east-1.amazonaws.com/` for `https://github.com/cBioPortal/datahub/raw/master/public/brca_tcga_pan_can_atlas_2018/data_mutations.txt`, `oid sha256:9cb009b18e3ea2efbd7ae124c7a78490135e9a9e4288b1a5ee904f5546fa7d02`), filtering to non-silent variants (excluding `Silent`, `Intron`, `3'UTR`, `5'UTR`, `3'Flank`, `5'Flank`, `IGR`, `RNA`, `Targeted_Region`, `lincRNA`) matched by `Tumor_Sample_Barcode` to the 852 `"Unnamed: 0"` sample IDs for the same 249 `mu_` gene symbols from `data/brca_tcga_pancan_real_survival_OLD.csv`, **`360/852 (42.25%)` patients** have ≥ 1 mutation (`99/249` all-zero columns, max gene frequency `2.70%` in `MED12`). The 249 `mu_` columns were rebuilt as binary `0/1` indicators via `scripts/rebuild_brca_mutations.py`.

## `data/luad_tcga_pancan_real_survival.csv`

- **Provenance status:** **unverified (no patient IDs in the file; RNA and CN columns anonymized)**.
- **Download date:** downloaded on or before 2026-07-26 (first commit `ab1a0ca` for LUAD).
- **Cohort & columns:** `N = 507`, `183` observed `vital.status == 1` events, `1,739` columns (`rs_` RNA: `604`, `cn_` copy number: `800`, `mu_` mutation: `309`, `pp_` protein: `20`; plus `vital.status`, `time`, and 4 clinical columns).
- **Clinical column renames (`clinical_rename` in `configs/luad_config.yaml`):** `PR.Status` → `stage`, `ER.Status` → `sex`, `HER2.Final.Status` → `age`, `histological.type` → `histology`.
- **Modality data types (inferred from values):** raw-count RNA (`rs_`, min `0.0`, max `499673.1909`), half-step CN (`cn_`, values in `{-2, -1, 0, 1, 1.5, 2}`), binary/count mutations (`mu_`), and zero-filled dummy protein placeholders (`pp_`, all `0`).
