# Deep Holistic Orthogonal Fusion (DHOF) for Multi-Omics Cancer Survival Analysis

A PyTorch implementation of the **Deep Holistic Orthogonal Fusion (DHOF)** framework
for multi-omics overall-survival prediction, evaluated across two independent TCGA cohorts
(**TCGA-BRCA**, *N* = 852; **TCGA-LUAD**, *N* = 507) with rigorous paired statistical testing.

DHOF integrates genomic (Copy Number Variation + Somatic Mutations), transcriptomic
(RNA-Seq), proteomic (RPPA, where available), and clinical features.  A
**Frobenius-norm cross-correlation penalty** forces modality-specific latent embeddings
to be orthogonal, and a **VICReg-style variance-preservation term** prevents embedding
collapse — both optimised jointly with a **deep Cox Proportional-Hazards loss**.

---

## Abstract & Key Empirical Findings

> **Honest framing first.** DHOF shows a *directional* but *statistically non-significant*
> improvement over all baselines at current TCGA sample sizes.  Any claim of superiority
> must be qualified by the power analysis below.

1. **Directional improvement.** On TCGA-BRCA DHOF achieves a mean test C-index of
   **0.6495 ± 0.0802**, compared with Naïve Concatenation (0.6267 ± 0.0586),
   Attention-Guided Fusion (0.6073 ± 0.0470), CoxNet (0.6196 ± 0.0573), and
   RSF (0.6384 ± 0.0541).  On TCGA-LUAD the mean C-index is **0.6422 ± 0.0516**
   vs Naïve Concat (0.6151 ± 0.0474), Attention Fusion (0.6110 ± 0.0529),
   CoxNet (0.6089 ± 0.0612), and RSF (0.6271 ± 0.0498).

2. **Statistical non-significance.** Under the Nadeau & Bengio (2003) corrected
   resampled *t*-test — which inflates variance to account for data overlap across
   25 repeated CV splits — all pairwise gains are **non-significant after
   Holm–Bonferroni adjustment** (*p*_adj = 1.0000 for all comparisons in both cohorts).
   Effect sizes are small-to-medium (BRCA vs Concat: Cohen's *d* = 0.286;
   LUAD vs Concat: Cohen's *d* = 0.640).

3. **Hyperparameter selection is zero-leakage.** λ_orth was chosen via internal
   3-seed × 5-fold cross-validation **strictly on train/val splits** before touching
   held-out test splits (BRCA: λ = 2.0; LUAD: λ = 0.5).

4. **VICReg variance term cohort-dependent.** On BRCA, removing it (No-Var ablation)
   yields 0.6527 — slightly *above* full DHOF — indicating orthogonality alone drives
   performance in the larger cohort.  On LUAD, full DHOF (0.6422) beats No-Var (0.6350),
   suggesting variance stabilisation helps in sparser settings.

5. **Risk stratification is inconsistent.** Kaplan–Meier log-rank *p* < 0.05 in only
   48 % of BRCA splits (median *p* = 0.0546) and 52 % of LUAD splits (median *p* = 0.0302),
   driven by low event counts and high censoring.

6. **Mask-aware protein imputation improves LUAD.** Replacing zero-imputed RPPA
   placeholders with a per-sample `has_protein` gate raises LUAD mean C-index from
   **0.6410 ± 0.0482** (zero-impute) to **0.6504 ± 0.0471** (mask-aware) across the
   same 25-split protocol (see `raw_scores_luad.json`).

---

## Methodological Rigour & Evaluation Design

| Design Choice | Detail |
|:---|:---|
| **Split protocol** | 5 × 5 repeated stratified CV = 25 paired test splits |
| **Hyperparameter selection** | Strictly on val folds; test splits locked until final evaluation |
| **Statistical test** | Nadeau & Bengio (2003) corrected resampled *t*-test |
| **Multiple-comparison correction** | Holm–Bonferroni across all 21 pairwise model comparisons |
| **Reproducibility** | All raw fold scores in `results/raw_scores.json` / `results_luad/raw_scores.json` |
| **Paired comparisons** | All 5–7 models share identical random seed per fold |
| **Gradient safety** | CoxPH loss returns `hazard.sum() * 0` for fully-censored batches |

---

## Benchmark Results & Paired Hypothesis Testing

### Primary Cohort — TCGA-BRCA (*N* = 852, 119 events)

λ_orth = 2.0 selected on internal validation (mean val C-index 0.7995 ± 0.0837).

<!-- AUTO-GENERATED-TABLE:BRCA:START -->

| Model | Mean ± SD | 95 % Bootstrap CI | Δ vs DHOF | Cohen's *d* | *p*_adj |
|:---|:---:|:---:|:---:|:---:|:---:|
| **DHOF (Full)** | **0.6447 ± 0.0872** | [0.613, 0.670] | — | — | — |
| **No-Var Ablation** | 0.6583 ± 0.0683 | [0.622, 0.678] | +0.0137 | -0.28 | 1.000 |
| Naïve Concatenation | 0.6249 ± 0.0507 | [0.593, 0.646] | -0.0198 | 0.24 | 1.000 |
| No-Orth Ablation | 0.6158 ± 0.0750 | [0.581, 0.636] | -0.0289 | 0.36 | 1.000 |
| CoxNet | 0.6157 ± 0.0484 | [0.587, 0.640] | -0.0289 | 0.31 | 1.000 |
| Attention Fusion | 0.6022 ± 0.0513 | [0.559, 0.616] | -0.0425 | 0.52 | 1.000 |
| RSF | 0.5739 ± 0.0777 | [0.542, 0.595] | -0.0708 | 0.66 | 1.000 |

<!-- AUTO-GENERATED-TABLE:BRCA:END -->

---

### External Validation Cohort — TCGA-LUAD (*N* = 507, 183 events)

λ_orth = 0.5 selected on internal validation (mean val C-index 0.6962 ± 0.0473).

<!-- AUTO-GENERATED-TABLE:LUAD:START -->

| Model | Mean ± SD | 95 % Bootstrap CI | Δ vs DHOF | Cohen's *d* | *p*_adj |
|:---|:---:|:---:|:---:|:---:|:---:|
| **DHOF (Full)** | **0.6422 ± 0.0527** | [0.621, 0.664] | — | — | — |
| **No-Var Ablation** | 0.6350 ± 0.0504 | [0.616, 0.654] | -0.0072 | 0.22 | 1.000 |
| No-Orth Ablation | 0.6206 ± 0.0502 | [0.603, 0.640] | -0.0216 | 0.38 | 1.000 |
| Naïve Concatenation | 0.6151 ± 0.0484 | [0.598, 0.635] | -0.0271 | 0.64 | 1.000 |
| Attention Fusion | 0.6110 ± 0.0540 | [0.593, 0.632] | -0.0312 | 0.59 | 1.000 |

<!-- AUTO-GENERATED-TABLE:LUAD:END -->

---

### Missing-Modality Ablation — LUAD Protein (25 splits, same seeds)

| Strategy | Mean C-index | SD |
|:---|:---:|:---:|
| `zero_impute` (baseline) | 0.6410 | 0.0482 |
| `mask_aware` (per-sample gate) | **0.6504** | 0.0471 |

Full fold-level scores in `results_luad/raw_scores_luad.json`.

---

## Feature Importance (Gradient Attribution, BRCA Best Fold)

Gradient-based attribution scores are computed on the best-performing DHOF fold via
`generate_feature_importance_report()` in `src/evaluate.py`.

| Modality | Top Feature | Mean |grad| |
|:---|:---|:---:|
| DNA (CN+Mutation) | `cn_MRGPRD` | 0.001792 |
| RNA (expression) | `rs_PALM2AKAP2` | 0.002085 |
| Protein (RPPA, BRCA only) | `pp_CHEK1|Chk1_pS345` | 0.002574 |

Full per-modality rankings saved to `results/top_genes_dna.csv`, `results/top_genes_rna.csv`,
`results/top_proteins.csv`, and companion bar-chart PNGs.

---

## Limitations

1. **Inadequate statistical power.** Our empirical power-curve analysis
   (`results/power_curve.png`, `results_luad/power_curve.png`) shows that achieving
   80 % power at α = 0.05 for the observed effect sizes (*d* ≈ 0.28–0.64) requires
   *N* > 2,000 patients.  Both cohorts are underpowered; results must be treated as
   **hypothesis-generating**.

2. **Borderline risk-group separation.** Median log-rank *p*-values
   (BRCA: 0.0546; LUAD: 0.0302) imply risk stratification fails significance in
   ~48–52 % of random splits.

3. **Missing proteomic data in LUAD.** RPPA is entirely absent from the TCGA-LUAD
   GDC download; 20 zero-filled dummy columns are used.  The new `mask_aware` strategy
   gates these samples out of the OrthogonalityLoss cross-correlation and
   VariancePreservationLoss, and zeros the protein embedding contribution to fusion
   — a meaningful improvement, but not a substitute for real RPPA data.

4. **High censoring in BRCA.** 86 % right-censored (119/852 events) restricts the
   effective sample size for Cox log-likelihood estimation.

5. **Single-task survival only.** The framework does not jointly model sub-type
   classification or treatment response, which might provide a richer training signal.

---

## Model Hyperparameters

| Hyperparameter | Value |
|:---|:---|
| Learning rate | 1e-3 |
| Optimizer | Adam (weight decay 1e-3) |
| Max epochs | 200 |
| Early-stop patience | 20 epochs |
| LR scheduler | ReduceLROnPlateau (factor 0.5, patience 10, min_lr 1e-6) |
| Batch size | 64 |
| Encoder architecture | FC[Input → 64 → 32] → 16-d embedding (8-d clinical) |
| Fusion head | FC[56 → 32 → 1] (Cox log-hazard) |
| Dropout | 0.3 |
| λ_orth | 2.0 (BRCA) / 0.5 (LUAD) — val-selected |
| λ_var | 0.1 |
| Repeated CV seeds | [42, 43, 44, 45, 46] → 25 test splits |
| Total parameters | ~127,000 |

---

## Repository Structure

```
Project/
├── src/                          ← Canonical source (all experiments use this)
│   ├── __init__.py
│   ├── data_pipeline.py          ← Loading, imputation, standardisation, Dataset
│   ├── losses.py                 ← CoxPH, OrthogonalityLoss, VariancePreservation, CombinedLoss
│   ├── model.py                  ← DHOF, ConcatBaseline, AttentionFusionBaseline
│   ├── train.py                  ← 5×5 repeated CV loop + hyperparameter sweep
│   ├── evaluate.py               ← C-index, KM plots, Nadeau-Bengio t-test, feature importance
│   └── utils.py                  ← Config loading, seeding, device detection
├── configs/
│   ├── default_config.yaml       ← TCGA-BRCA settings
│   └── luad_config.yaml          ← TCGA-LUAD settings (+ missing_modality_strategy)
├── tests/                        ← Pytest unit tests (no real CSV dependency)
│   ├── test_losses.py
│   └── test_data_pipeline.py
├── results/                      ← BRCA evaluation artefacts (PNGs, JSON; .pt excluded)
├── results_luad/                 ← LUAD evaluation artefacts
├── archive/                      ← Superseded versions (empty src/ stubs; reference only)
│   ├── ARCHIVE_NOTES.md
│   ├── previous_version/
│   └── classification_version/
├── smoke_test.py                 ← Quick end-to-end pipeline check (5 epochs, 1 fold)
├── smoke_test_baselines.py       ← Baseline + bootstrap + statistical-test smoke check
├── run_luad_ablation.py          ← Missing-modality ablation script (LUAD, 25 splits)
├── requirements.txt              ← Pinned runtime dependencies
├── requirements-dev.txt          ← Dev/test dependencies (pytest)
├── pytest.ini                    ← Pytest config
└── .gitignore
```

> **Note on checkpoints.** `.pt` model files are excluded from Git by `.gitignore`
> (each checkpoint is ~500 KB–2 MB; 25 splits × 7 models = 175 files).
> To regenerate: `python -m src.train --config configs/default_config.yaml`

---

## Quick Start

```bash
# 1. Create virtual environment and install dependencies
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Run unit tests (no CSV required)
pip install -r requirements-dev.txt
python -m pytest

# 3. Smoke test (requires BRCA CSV)
python smoke_test.py

# 4. Full 5×5 repeated CV — BRCA primary benchmark
python -m src.train --config configs/default_config.yaml

# 5. LUAD external validation
python -m src.train --config configs/luad_config.yaml

# 6. LUAD missing-modality ablation (zero_impute vs mask_aware)
python run_luad_ablation.py
```

Output figures (Kaplan–Meier, orthogonality heatmaps, sensitivity sweep, power curve,
feature importance) are written to `results/` (BRCA) and `results_luad/` (LUAD).

---

## Running Tests

Unit tests live in `tests/` and use **synthetic fixtures only** — no real CSV files needed.

```bash
python -m pytest          # from Project/ root
```

| Test file | Coverage |
|:---|:---|
| `test_losses.py` | CoxPH (fully-censored batch), OrthogonalityLoss (correlated > orthogonal), VariancePreservation (std≈1 → ~0; collapsed → high), CombinedLoss (dict keys + weighted sum) |
| `test_data_pipeline.py` | `standardize_modalities` (no val leakage into scaler fit), `load_and_separate` (prefix split: rs_/cn_/mu_/pp_), `encode_clinical_split` (mode imputed from train only) |

Pytest configuration is in `pytest.ini`; the `pythonpath = .` setting ensures `src`
imports resolve correctly without installation.

---

## Data

Data is **not included** in this repository (TCGA data access requires dbGaP/GDC approval).

| Dataset | Expected path | Samples | Events |
|:---|:---|:---:|:---:|
| TCGA-BRCA | `../BRCA_Dataset/brca_tcga_pancan_real_survival.csv` | 852 | 119 |
| TCGA-LUAD | `../BRCA_Dataset/luad_tcga_pancan_real_survival.csv` | 507 | 183 |

Column naming convention: `rs_` (RNA), `cn_` (copy number), `mu_` (mutation), `pp_` (protein).

---

## Citation

If you use this codebase, please cite:

```
@misc{dhof2026,
  title  = {Deep Holistic Orthogonal Fusion for Multi-Omics Cancer Survival Analysis},
  author = {Pavit},
  year   = {2026},
  url    = {https://github.com/Ark7739/MultiOmics_Survival_Analysis_Model_Research_Paper}
}
```
