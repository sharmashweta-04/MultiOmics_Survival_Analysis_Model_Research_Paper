# Deep Holistic Orthogonal Fusion (DHOF) Network for Multi-Omics Cancer Survival Analysis

A PyTorch implementation of the **Deep Holistic Orthogonal Fusion (DHOF)** framework for multi-omics cancer overall survival prediction, with rigorous statistical evaluation and paired hypothesis testing across two independent TCGA cohorts (**TCGA-BRCA** and **TCGA-LUAD**).

DHOF integrates genomic (Copy Number + Somatic Mutations), transcriptomic (RNA-Seq expression), proteomic (RPPA protein abundance, where available), and clinical features using a **Frobenius-norm cross-correlation penalty** that enforces orthogonality between modality-specific latent embeddings, coupled with a **Deep Cox Proportional Hazards loss**.

---

## Abstract & Key Empirical Findings

1. **Directional Improvement Across Independent Cohorts**: On both primary (**TCGA-BRCA**, $N=852$) and external (**TCGA-LUAD**, $N=507$) cohorts, DHOF achieves higher mean test concordance (BRCA C-index $0.6495 \pm 0.0802$; LUAD C-index $0.6422 \pm 0.0516$) compared to Naïve Concatenation (BRCA: $0.6267 \pm 0.0586$; LUAD: $0.6151 \pm 0.0474$) and Attention-Guided Cross-Modal Fusion (MOGONet/PathFormer style, BRCA: $0.6073 \pm 0.0470$; LUAD: $0.6110 \pm 0.0529$).
2. **Statistical Non-Significance Under Resampled Correction**: Under the Nadeau & Bengio (2003) corrected resampled $t$-test (which inflates variance to account for data overlap across 25 repeated CV splits), the observed performance gain is **statistically non-significant** after Holm-Bonferroni adjustment ($p_{\text{adj}} = 1.0000$ for both cohorts). The effect sizes are small-to-medium (BRCA vs. Concat: Cohen's $d = 0.286$; LUAD vs. Concat: Cohen's $d = 0.640$).
3. **Hyperparameter Selection Protocol**: $\lambda_{\text{orth}}$ was selected via internal 3-seed × 5-fold cross-validation conducted **strictly on the training/validation splits** of each respective cohort before touching held-out test splits. On BRCA validation splits, $\lambda_{\text{orth}}=2.0$ was selected; on LUAD validation splits, $\lambda_{\text{orth}}=0.5$ was selected. Held-out test splits were locked away and never accessed during hyperparameter selection.
4. **Cohort-Dependent Utility of VICReg Variance Penalty**: Removing the VICReg variance preservation term (No-Var ablation, $\lambda_{\text{var}}=0$) yields $0.6527$ on BRCA (slightly higher than full DHOF's $0.6495$), indicating that orthogonality alone drives performance in BRCA. On LUAD, full DHOF ($0.6422$) outperforms No-Var ($0.6350$), suggesting the variance term provides a modest stability benefit in smaller, sparser cohorts.
5. **Modest and Inconsistent Risk Stratification**: Kaplan-Meier risk group separation ($p < 0.05$ log-rank test) is achieved in only **48.0% of test splits on BRCA** (median log-rank $p = 0.0546$, not significant) and **52.0% of test splits on LUAD** (median log-rank $p = 0.0302$). This inconsistency is driven by low event counts ($N_{\text{events}}=119$ in BRCA) and high right-censoring.

---

## Methodological Rigor & Evaluation Design

- **Zero-Data-Leakage Validation**: Hyperparameter grid sweeps were run strictly on validation folds across 3 seeds × 5 folds = 15 runs per $\lambda$, using per-call deterministic seed control.
- **Seed-Fixed Paired Comparisons**: In each of the 25 test splits, all 5 evaluated models (DHOF, Concat, Attention Fusion, No-Orth, No-Var) shared the *same* random network initialization seed.
- **Nadeau & Bengio (2003) Corrected $t$-Test**: Paired variance correction computed via $\sigma_{\text{corr}}^2 = (\frac{1}{JK} + \frac{n_{\text{test}}}{n_{\text{train}}}) \cdot s_\Delta^2$.
- **Holm-Bonferroni Correction**: Applied across all pairwise model comparisons within each cohort.
- **Audit Reproducibility**: All raw fold scores, log-rank $p$-values, and test statistics are saved in `results/raw_scores.json` and `results_luad/raw_scores.json`.

---

## Benchmark Results & Paired Hypothesis Testing

### 1. Primary Cohort: TCGA-BRCA ($N=852$ Patients, 119 Events)

Hyperparameter selection on internal validation folds: $\lambda_{\text{orth}}=2.0$ selected (Mean Val C-index $0.7995 \pm 0.0837$).

| Model / Baseline | Test C-index (Mean ± SD) | vs DHOF: $\Delta$ | Cohen's $d$ | Paired $t_{\text{corr}}$ | $p_{\text{raw}}$ | $p_{\text{adj}}$ | 95% Confidence Interval |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **No-Var Ablation ($\lambda_{\text{var}}=0$)** | **0.6527 ± 0.0672** | +0.0032 | -0.081 | -0.136 | 0.8933 | 1.0000 | [-0.0522, +0.0458] |
| **DHOF (Full, $\lambda=2.0$)** | **0.6495 ± 0.0802** | — | — | — | — | — | — |
| Naive Concat Baseline | 0.6267 ± 0.0586 | -0.0227 | 0.286 | 0.481 | 0.6352 | 1.0000 | [-0.0749, +0.1203] |
| No-Orth Ablation ($\lambda=0$) | 0.6137 ± 0.0723 | -0.0358 | 0.448 | 0.753 | 0.4587 | 1.0000 | [-0.0623, +0.1339] |
| Attention Fusion (MOGONet style) | 0.6073 ± 0.0470 | -0.0421 | 0.508 | 0.854 | 0.4016 | 1.0000 | [-0.0597, +0.1439] |

---

### 2. External Validation Cohort: TCGA-LUAD ($N=507$ Patients, 183 Events)

Hyperparameter selection on internal validation folds: $\lambda_{\text{orth}}=0.5$ selected (Mean Val C-index $0.6962 \pm 0.0473$).

| Model / Baseline | Test C-index (Mean ± SD) | vs DHOF: $\Delta$ | Cohen's $d$ | Paired $t_{\text{corr}}$ | $p_{\text{raw}}$ | $p_{\text{adj}}$ | 95% Confidence Interval |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **DHOF (Full, $\lambda=0.5$)** | **0.6422 ± 0.0516** | — | — | — | — | — | — |
| No-Var Ablation ($\lambda_{\text{var}}=0$) | 0.6350 ± 0.0494 | -0.0072 | 0.220 | 0.370 | 0.7145 | 1.0000 | [-0.0328, +0.0472] |
| No-Orth Ablation ($\lambda=0$) | 0.6206 ± 0.0492 | -0.0216 | 0.379 | 0.639 | 0.5284 | 1.0000 | [-0.0481, +0.0914] |
| Naive Concat Baseline | 0.6151 ± 0.0474 | -0.0271 | 0.640 | 1.078 | 0.2916 | 1.0000 | [-0.0247, +0.0789] |
| Attention Fusion (MOGONet style) | 0.6110 ± 0.0529 | -0.0312 | 0.590 | 0.995 | 0.3294 | 1.0000 | [-0.0335, +0.0960] |

---

## Limitations

1. **Inadequate Statistical Power**: Our empirical power curve analysis (`results/power_curve.png` & `results_luad/power_curve.png`) demonstrates that under Nadeau & Bengio variance correction, achieving 80% statistical power at $\alpha=0.05$ for the observed effect sizes ($d \approx 0.28\text{--}0.64$) requires **$N > 2,000$ patients**. Consequently, both TCGA-BRCA ($N=852$) and TCGA-LUAD ($N=507$) cohorts are underpowered for confirmatory hypothesis testing. Results must be treated as **hypothesis-generating**.
2. **Borderline Risk Group Separation**: Median log-rank $p$-values across held-out splits ($p = 0.0546$ for BRCA; $p = 0.0302$ for LUAD) show that risk group separation fails to reach significance in ~48--52% of random splits.
3. **Missing Proteomic Data in LUAD**: RPPA protein abundance data was unavailable in the TCGA-LUAD GDC download, necessitating zero-imputed placeholder features for the protein modality encoder.
4. **Censoring Rates**: High right-censoring in TCGA-BRCA (86% censored, 119 uncensored deaths) restricts the effective sample size for survival log-likelihood estimation.

---

## Model Hyperparameters & Experimental Setup

| Hyperparameter | Setting |
|:---|:---|
| Learning Rate | 1e-3 |
| Optimizer | Adam (weight decay = 1e-3) |
| Maximum Epochs | 200 |
| Early Stopping Patience | 20 epochs |
| Learning Rate Scheduler | ReduceLROnPlateau (factor=0.5, patience=10, min_lr=1e-6) |
| Batch Size | 64 |
| Modality Encoder Architecture | FC[Input → 64 → 32] → 16-d embedding (8-d for clinical) |
| Fusion Head Architecture | FC[56 → 32 → 1] (Cox log-hazard output) |
| Dropout Rate | 0.3 |
| $\lambda_{\text{orth}}$ Weight | 2.0 (BRCA), 0.5 (LUAD) — internal validation-selected |
| $\lambda_{\text{var}}$ Weight | 0.1 |
| Repeated CV Random Seeds | [42, 43, 44, 45, 46] (5 repeats × 5 folds = 25 test splits) |
| Total Trainable Parameters | ~136,000 |

---

## Quick Start & Execution

```bash
# 1. Install required dependencies
pip install -r requirements.txt

# 2. Run initial pipeline smoke test
python smoke_test.py

# 3. Run primary benchmark on TCGA-BRCA
python -m src.train --config configs/default_config.yaml

# 4. Run external validation benchmark on TCGA-LUAD
python -m src.train --config configs/luad_config.yaml
```

All evaluation figures (Kaplan-Meier risk stratification curves, Pearson cross-correlation heatmaps, sensitivity sweeps, empirical power curves) are generated automatically in `results/` (BRCA) and `results_luad/` (LUAD).
