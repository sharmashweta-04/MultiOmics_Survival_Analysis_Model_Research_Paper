# Paper Synchronization Summary

All numbers below are generated directly from `results/raw_scores.json` (TCGA-BRCA, *N* = 852, 119 events) and `results_luad/raw_scores.json` (TCGA-LUAD, *N* = 507, 183 events).

## (a) Final Mean ± SD C-Index (25 Paired Splits)

### TCGA-BRCA
| Model | Mean ± SD | 95% Percentile Interval (25 Splits) |
|:---|:---:|:---:|
| DHOF (Full) | 0.6523 ± 0.0589 | [0.5317, 0.7434] |
| No-Var Ablation | 0.6573 ± 0.0594 | [0.5449, 0.7498] |
| No-Orth Ablation | 0.6084 ± 0.0848 | [0.4575, 0.7493] |
| Naïve Concatenation | 0.6124 ± 0.0568 | [0.5225, 0.7063] |
| Attention Fusion | 0.6115 ± 0.0722 | [0.4831, 0.7424] |
| CoxNet | 0.6235 ± 0.0647 | [0.4933, 0.7024] |
| RSF | 0.5961 ± 0.0587 | [0.4982, 0.6883] |

### TCGA-LUAD
| Model | Mean ± SD | 95% Percentile Interval (25 Splits) |
|:---|:---:|:---:|
| DHOF (Full) | 0.6419 ± 0.0595 | [0.5573, 0.7403] |
| No-Var Ablation | 0.6331 ± 0.0637 | [0.5194, 0.7395] |
| No-Orth Ablation | 0.5892 ± 0.0505 | [0.4934, 0.6781] |
| Naïve Concatenation | 0.5991 ± 0.0513 | [0.4865, 0.6835] |
| Attention Fusion | 0.5790 ± 0.0641 | [0.4817, 0.7142] |
| CoxNet | 0.6010 ± 0.0547 | [0.4948, 0.6861] |
| RSF | 0.6061 ± 0.0600 | [0.4933, 0.7029] |

## (b) Pairwise Comparisons (DHOF vs Each Baseline/Ablation, Nadeau–Bengio Corrected *t*-test + 6-way Holm–Bonferroni)

### TCGA-BRCA
| Comparison | Δ (DHOF − Baseline) | Cohen's *d* | Raw *p* | Holm-adjusted *p* |
|:---|:---:|:---:|:---:|:---:|
| DHOF vs No-Var Ablation | -0.0049 | -0.201 | 0.7374 | 1.0000 |
| DHOF vs No-Orth Ablation | +0.0439 | 0.828 | 0.1754 | 0.8962 |
| DHOF vs Naïve Concatenation | +0.0399 | 0.884 | 0.1494 | 0.8962 |
| DHOF vs Attention Fusion | +0.0408 | 0.718 | 0.2382 | 0.9526 |
| DHOF vs CoxNet | +0.0288 | 0.384 | 0.5232 | 1.0000 |
| DHOF vs RSF | +0.0563 | 0.672 | 0.2685 | 0.9526 |

### TCGA-LUAD
| Comparison | Δ (DHOF − Baseline) | Cohen's *d* | Raw *p* | Holm-adjusted *p* |
|:---|:---:|:---:|:---:|:---:|
| DHOF vs No-Var Ablation | +0.0088 | 0.318 | 0.5964 | 0.9487 |
| DHOF vs No-Orth Ablation | +0.0527 | 1.111 | 0.0733 | 0.4400 |
| DHOF vs Naïve Concatenation | +0.0428 | 0.814 | 0.1825 | 0.7298 |
| DHOF vs Attention Fusion | +0.0629 | 1.008 | 0.1021 | 0.5106 |
| DHOF vs CoxNet | +0.0409 | 0.664 | 0.2741 | 0.8223 |
| DHOF vs RSF | +0.0358 | 0.431 | 0.4744 | 0.9487 |

## (c) Median Validation-vs-Test C-Index Gap

| Cohort | Median (Val − Test) C-index |
|:---|:---:|
| TCGA-BRCA | +0.0909 |
| TCGA-LUAD | +0.0736 |

*Note (Limitation):* This ~+0.07 optimism gap arises from selecting the best epoch and per-split `lambda_orth` on the validation C-index.

## (d) Mean Cross-Correlation Frobenius Norm (Test Embeddings, Within-Cohort Only)

| Cohort | DHOF (Full) | No-Orth Ablation | Null Baseline (Row-Permuted) |
|:---|:---:|:---:|:---:|
| TCGA-BRCA | 0.9624 | 1.4722 | 1.1708 |
| TCGA-LUAD | 0.8846 | 1.0003 | 0.8462 |

*Note:* `compute_frobenius_norm` divides by all 3 omics pairs even in LUAD where only 1 pair (DNA–RNA) is active; therefore, Frobenius norms should be compared within-cohort only (BRCA: 1.0305 vs 1.5015; LUAD: modest reduction from 1.0003 to 0.8846).

## (e) Kaplan–Meier Log-Rank Significance Rate & Median *p*-Value

| Cohort | Splits with *p* < 0.05 | Median Log-Rank *p* |
|:---|:---:|:---:|
| TCGA-BRCA | 56.0% | 2.8548e-02 |
| TCGA-LUAD | 64.0% | 3.4103e-02 |

## (f) Implemented Formulas, Hyperparameters, and Preprocessing

- **Modalities in orthogonality & variance losses:** Only the **3 omics modalities (`[z_dna, z_rna, z_protein]`)** are passed in `embeddings` and penalized by `OrthogonalityLoss` and `VariancePreservationLoss`. Clinical features (`z_clinical`) are concatenated in the fusion head only and are **not** decorrelated.
- **Orthogonality loss (`OrthogonalityLoss` in `src/losses.py`):** Mean over all active omics pairs of the squared Frobenius norm of the Pearson cross-correlation matrix between standardized batch embeddings:
  `L_orth = (1 / P) * sum_{i<j} || (Z_i^T Z_j) / B_eff ||_F^2`, where each `Z_m` is column-centered and divided by `(std + 1e-8)`.
- **Variance preservation loss (`VariancePreservationLoss` in `src/losses.py`):** Mean over active omics modalities of `mean(relu(1.0 - sqrt(var(Z_m) + 1e-4)))`.
- **Cox partial likelihood loss (`CoxPHLoss` in `src/losses.py`):** Negative Cox partial log-likelihood normalized by the number of observed events in the batch (`-sum(partial_ll * events) / n_events`; returns `hazard.sum() * 0.0` if `n_events == 0`).
- **Combined loss:** `L_total = L_cox + lambda_orth * L_orth + lambda_var * L_var`, with `lambda_var = 0.1` for DHOF/No-Orth and `lambda_orth` selected per split from `[0.0, 0.1, 0.5, 1.0, 2.0]` on validation C-index.
- **Optimization & splits:** 5 × 5 repeated stratified CV (`seeds = [42, 43, 44, 45, 46]`, `n_folds = 5`, 25 outer splits); each outer `train_val` (80%) is split 80/20 via stratified `train_test_split` (`random_state = seed * 100 + fold`), yielding 64% train / 16% val / 20% test. Batch size = `64` (`drop_last = len(train) > 256`), optimizer = `Adam(lr=0.001, weight_decay=1e-3)`, gradient clipping `max_norm=1.0`, scheduler = `ReduceLROnPlateau(mode="max", factor=0.5, patience=10, min_lr=1e-6)`, max epochs = `200`, early-stopping patience = `20`. Classical baseline grids: CoxNet `alpha` ∈ `[0.05, 0.1, 0.5, 1.0]` (`l1_ratio=0.5`), RSF `(n_estimators, max_depth)` ∈ `[(50, 3), (50, 5), (100, 3), (100, 5), (100, 7)]`.
- **Modality preprocessing (`prepare_fold_data_3way` in `src/data_pipeline.py`):**
  - *Mutation (`mu_`)*: keep columns with at least 1 non-zero entry in the training split; median-impute any NaNs using train medians.
  - *Copy number (`cn_`)*: median-impute any NaNs using train medians.
  - *RNA (`rs_`)*: median-impute any NaNs using train medians; apply `log2(x + 1)` to columns whose **training-split** values are all `>= 0` (triggers on 0/604 columns in pre-scaled BRCA and 604/604 columns in LUAD raw counts); fit `StandardScaler` on train and transform train/val/test; clip to `[-5, 5]`.
  - *Protein (`pp_`)*: median-impute any NaNs using train medians; fit `StandardScaler` on train and transform train/val/test; clip to `[-5, 5]`.
- **Clinical features (`clinical_rename` + `encode_clinical_split`):**
  - *BRCA:* `age` (numeric: train-median imputation + train-fit `StandardScaler`), `pam50_subtype`, `stage`, `t_stage` (categorical: train-mode imputation + `OneHotEncoder(handle_unknown="ignore")`).
  - *LUAD:* `clinical_numeric_1` (unidentified numeric variable (0 to 154); train-median imputation + train-fit `StandardScaler`), `stage`, `sex`, `histology` (categorical: train-mode imputation + `OneHotEncoder(handle_unknown="ignore")`).
- **LUAD protein handling:** `configs/luad_config.yaml` sets `missing_modality_strategy: mask_aware`. `MultiOmicsDataset` sets `has_protein = (|protein|.sum(axis=1) > 1e-7)`, which is `0` for all 507 LUAD samples. In `OrthogonalFusionNetwork.forward`, `z_protein` is multiplied by `has_protein`, and in `OrthogonalityLoss` / `VariancePreservationLoss`, protein pairs/terms are skipped when fewer than 2 samples have `has_protein > 0.5`.
