# Deep Holistic Orthogonal Fusion (DHOF) for Multi-Omics Cancer Survival Analysis

A PyTorch implementation of the **Deep Holistic Orthogonal Fusion (DHOF)** framework
for multi-omics overall-survival prediction, evaluated across two TCGA cohorts
(**TCGA-BRCA**, *N* = 852; **TCGA-LUAD**, *N* = 507) with paired statistical testing.

DHOF integrates genomic (Copy Number Variation + Somatic Mutations), transcriptomic
(RNA-Seq), proteomic (RPPA, where available), and clinical features. A
**Frobenius-norm cross-correlation penalty** encourages the three omics modality
embeddings (DNA, RNA, and protein; clinical features are not penalized) to be
orthogonal, and a **VICReg-style variance-preservation term** prevents embedding
collapse — both optimised jointly with a **deep Cox Proportional-Hazards loss**.

---

## Key Empirical Findings

> **Honest framing first.** DHOF outperforms all non-ablated baselines on both cohorts,
> though on TCGA-BRCA the No-Var ablation (0.6573 ± 0.0594) slightly exceeds full DHOF
> (0.6523 ± 0.0589), and all pairwise differences are **not statistically significant** after
> Holm–Bonferroni correction under the Nadeau & Bengio (2003) corrected resampled *t*-test.

1. **Directional improvement over baselines.** On TCGA-BRCA, DHOF achieves a mean test C-index of
   **0.6523 ± 0.0589**, compared with No-Var Ablation (0.6573 ± 0.0594),
   CoxNet (0.6235 ± 0.0647), Naïve Concatenation (0.6124 ± 0.0568),
   Attention Fusion (0.6115 ± 0.0722), No-Orth Ablation (0.6084 ± 0.0848), and
   RSF (0.5961 ± 0.0587). On TCGA-LUAD, DHOF achieves **0.6419 ± 0.0595**
   compared with No-Var Ablation (0.6331 ± 0.0637), RSF (0.6061 ± 0.0600),
   CoxNet (0.6010 ± 0.0547), Naïve Concatenation (0.5991 ± 0.0513),
   No-Orth Ablation (0.5892 ± 0.0505), and Attention Fusion (0.5790 ± 0.0641).

2. **Statistical non-significance.** Under the Nadeau & Bengio (2003) corrected
   resampled *t*-test across 25 repeated CV splits with 6-way Holm–Bonferroni adjustment
   (DHOF vs each of the 6 other models), all pairwise differences are non-significant
   (*p*_adj ≥ 0.8962 on BRCA; *p*_adj ≥ 0.4400 on LUAD).

3. **Per-split selection on validation data only.** Within each of the 25 outer splits,
   `lambda_orth` ∈ {0.0, 0.1, 0.5, 1.0, 2.0}, CoxNet `alpha`, and RSF hyperparameters are
   selected using that split's stratified validation set only, without touching held-out
   test splits. The `lambda_orth = 0.0` model is reused directly as the No-Orth ablation.

4. **Orthogonality reduces cross-modality correlation (within-cohort).** Mean test-embedding
   cross-correlation Frobenius norm drops from 1.4722 (No-Orth) to 0.9624 (DHOF;
   row-permuted null: 1.1708) on BRCA, and shows a modest reduction from 1.0003 (No-Orth)
   to 0.8846 (DHOF; row-permuted null: 0.8462) on LUAD (note that `compute_frobenius_norm`
   divides by 3 pairs even on LUAD where only DNA–RNA is active, so values are for
   within-cohort comparison only).

5. **Risk stratification.** Kaplan–Meier log-rank *p* < 0.05 in 56.0% of BRCA splits
   (median *p* = 2.8548e-02) and 64.0% of LUAD splits (median *p* = 3.4103e-02).

---

## Methodological Design

| Design Choice | Detail |
|:---|:---|
| **Split protocol** | 5 × 5 repeated stratified CV = 25 paired test splits (64% train / 16% val / 20% test) |
| **Hyperparameter selection** | Per-split selection on validation data only; test splits held out |
| **Statistical test** | Nadeau & Bengio (2003) corrected resampled *t*-test |
| **Multiple-comparison correction** | Holm–Bonferroni across the 6 DHOF-vs-baseline/ablation comparisons per cohort |
| **Reproducibility** | All raw fold scores in `results/raw_scores.json` and `results_luad/raw_scores.json` |
| **Paired comparisons** | All 7 models share identical splits and random seeds per fold |
| **Gradient safety** | CoxPH loss returns `hazard.sum() * 0` for fully-censored batches |

---

## Benchmark Results & Paired Hypothesis Testing

### Primary Cohort — TCGA-BRCA (*N* = 852, 119 events)

<!-- AUTO-GENERATED-TABLE:BRCA:START -->

| Model | Mean ± SD | 95% Percentile Interval | Δ vs DHOF | Cohen's *d* | *p*_adj |
|:---|:---:|:---:|:---:|:---:|:---:|
| **DHOF (Full)** | **0.6523 ± 0.0589** | [0.532, 0.743] | — | — | — |
| **No-Var Ablation** | 0.6573 ± 0.0594 | [0.545, 0.750] | +0.0049 | -0.20 | 1.000 |
| CoxNet | 0.6235 ± 0.0647 | [0.493, 0.702] | -0.0288 | 0.38 | 1.000 |
| Naïve Concatenation | 0.6124 ± 0.0568 | [0.522, 0.706] | -0.0399 | 0.88 | 0.896 |
| Attention Fusion | 0.6115 ± 0.0722 | [0.483, 0.742] | -0.0408 | 0.72 | 0.953 |
| No-Orth Ablation | 0.6084 ± 0.0848 | [0.457, 0.749] | -0.0439 | 0.83 | 0.896 |
| RSF | 0.5961 ± 0.0587 | [0.498, 0.688] | -0.0563 | 0.67 | 0.953 |

<!-- AUTO-GENERATED-TABLE:BRCA:END -->

---

### External Validation Cohort — TCGA-LUAD (*N* = 507, 183 events)

<!-- AUTO-GENERATED-TABLE:LUAD:START -->

| Model | Mean ± SD | 95% Percentile Interval | Δ vs DHOF | Cohen's *d* | *p*_adj |
|:---|:---:|:---:|:---:|:---:|:---:|
| **DHOF (Full)** | **0.6419 ± 0.0595** | [0.557, 0.740] | — | — | — |
| **No-Var Ablation** | 0.6331 ± 0.0637 | [0.519, 0.740] | -0.0088 | 0.32 | 0.949 |
| RSF | 0.6061 ± 0.0600 | [0.493, 0.703] | -0.0358 | 0.43 | 0.949 |
| CoxNet | 0.6010 ± 0.0547 | [0.495, 0.686] | -0.0409 | 0.66 | 0.822 |
| Naïve Concatenation | 0.5991 ± 0.0513 | [0.486, 0.684] | -0.0428 | 0.81 | 0.730 |
| No-Orth Ablation | 0.5892 ± 0.0505 | [0.493, 0.678] | -0.0527 | 1.11 | 0.440 |
| Attention Fusion | 0.5790 ± 0.0641 | [0.482, 0.714] | -0.0629 | 1.01 | 0.511 |

<!-- AUTO-GENERATED-TABLE:LUAD:END -->

---

## Feature Importance (Gradient Attribution, BRCA Best Fold)

Gradient-based attribution scores are computed on the best-performing DHOF fold via
`generate_feature_importance_report()` in `src/evaluate.py`.

| Modality | Top Feature | Mean \|grad\| |
|:---|:---|:---:|
| DNA (CN+Mutation) | `cn_MIR6754` | 0.006117 |
| RNA (expression) | `rs_CDH17` | 0.092321 |
| Protein (RPPA, BRCA only) | `pp_CDH3|P-Cadherin` | 0.057597 |

Full per-modality rankings are saved to `results/top_genes_dna.csv`,
`results/top_genes_rna.csv`, `results/top_proteins.csv`, and companion bar-chart PNGs.

---

## Limitations

1. **Non-significant pairwise differences.** Under the Nadeau & Bengio overlap-corrected
   test, none of the 6 pairwise comparisons reach significance after Holm–Bonferroni
   adjustment in either cohort.

2. **Borderline risk-group separation.** Log-rank *p* < 0.05 in 56.0% of BRCA splits
   and 64.0% of LUAD splits.

3. **Missing proteomic data in LUAD.** RPPA is absent in the TCGA-LUAD CSV (20 zero-filled
   columns). `configs/luad_config.yaml` uses `missing_modality_strategy: mask_aware`, which
   zeros `z_protein` before fusion and skips protein pairs in `OrthogonalityLoss` and
   `VariancePreservationLoss`.

4. **High censoring in BRCA.** 119 events out of 852 patients limits effective sample size
   for Cox partial log-likelihood estimation.

5. **Validation–test optimism gap.** Selecting the best epoch and per-split `lambda_orth`
   on the validation C-index introduces a median validation–test C-index gap of +0.0909
   on BRCA and +0.0736 on LUAD.

---

## Model Hyperparameters

| Hyperparameter | Value |
|:---|:---|
| Learning rate | 0.001 |
| Optimizer | Adam (weight decay 1e-3) |
| Max epochs | 200 |
| Early-stop patience | 20 epochs |
| LR scheduler | ReduceLROnPlateau (factor 0.5, patience 10, min_lr 1e-6) |
| Batch size | 64 |
| Encoder architecture | FC[Input → 64 → 32] → 16-d embedding (8-d clinical) |
| Fusion head | FC[56 → 32 → 1] (Cox log-hazard) |
| Dropout | 0.3 |
| λ_orth grid | [0.0, 0.1, 0.5, 1.0, 2.0] — per-split validation-selected |
| λ_var | 0.1 |
| Repeated CV seeds | [42, 43, 44, 45, 46] → 25 test splits |

---

## Repository Structure

```
Project/
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py          ← Loading, imputation, log2/scaling/clipping, clinical encoding
│   ├── losses.py                 ← CoxPH, OrthogonalityLoss, VariancePreservation, CombinedLoss
│   ├── model.py                  ← DHOF, ConcatBaseline, AttentionFusionBaseline
│   ├── train.py                  ← 5×5 repeated CV loop with per-split validation selection
│   ├── evaluate.py               ← C-index, KM plots, Nadeau–Bengio t-test, feature importance
│   └── utils.py                  ← Config loading, seeding, device detection
├── configs/
│   ├── default_config.yaml       ← TCGA-BRCA settings
│   └── luad_config.yaml          ← TCGA-LUAD settings (missing_modality_strategy: mask_aware)
├── scripts/
│   └── generate_readme_tables.py ← Regenerates README tables from raw_scores.json
├── tests/                        ← Pytest unit tests
├── results/                      ← BRCA evaluation outputs (PNGs, CSVs, raw_scores.json)
├── results_luad/                 ← LUAD evaluation outputs (PNGs, raw_scores.json)
├── smoke_test.py                 ← Quick end-to-end pipeline check (5 epochs, 1 fold)
├── smoke_test_baselines.py       ← Baseline + bootstrap + statistical-test smoke check
├── PAPER_SYNC.md                 ← Generated summary of metrics, formulas, and settings
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
└── .gitignore
```

---

## Quick Start

```bash
# 1. Create virtual environment and install dependencies
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt

# 2. Run unit tests
python -m pytest

# 3. Smoke test
python smoke_test.py

# 4. Full 5×5 repeated CV — BRCA and LUAD
python -m src.train --config configs/default_config.yaml
python -m src.train --config configs/luad_config.yaml

# 5. Regenerate README tables from raw_scores.json
python scripts/generate_readme_tables.py
```

---

## Data

TCGA-BRCA (`N` = 852, 119 events; `verified` against cBioPortal `brca_tcga_pan_can_atlas_2018`, `mu_` rebuilt from official MAF; `brca_tcga_pancan_real_survival_OLD.csv` is superseded) and TCGA-LUAD (`N` = 507, 183 events; `unverified`, best 4-field clinical match `449/507 = 88.56%` vs `luad_tcga`, `HER2.Final.Status` unidentified) CSVs are stored in `../data/`.
See [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md) for column prefix counts (`rs_`, `cn_`, `mu_`, `pp_`), clinical renames, inferred data types, and provenance details.

---

## Citation

If you use this codebase, please cite:

```
@misc{dhof2026,
  title  = {Deep Holistic Orthogonal Fusion for Multi-Omics Cancer Survival Analysis},
  author = {Suraj Shit, Arkdeep Dhanraj, Ashwariya Deora, Shweta Sharma, Manvi Jain, Mohnish Pillai, Parth Pare},
  year   = {2026},
  url    = {https://github.com/sharmashweta-04/MultiOmics_Survival_Analysis_Model_Research_Paper}
}
```
