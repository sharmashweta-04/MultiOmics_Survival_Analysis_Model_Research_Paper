"""
evaluate.py — Evaluation metrics, statistical testing (Nadeau & Bengio 2003
corrected resampled t-test, Holm-Bonferroni correction, Cohen's d),
simulation-based power curve analysis, biological interpretability, and baseline comparisons
for real multi-omics survival analysis.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from scipy.stats import t as t_dist, wilcoxon
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

from .utils import ensure_dir


# ==============================================================================
# 1. Concordance Index (C-index)
# ==============================================================================

def concordance_index_fast(
    predicted_hazard: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> float:
    """
    Fast vectorized C-index computation using lifelines.
    """
    try:
        from lifelines.utils import concordance_index as lifelines_ci
        return lifelines_ci(times, -predicted_hazard, events)
    except Exception:
        n = len(predicted_hazard)
        concordant, discordant, tied_risk = 0, 0, 0
        for i in range(n):
            if events[i] == 0:
                continue
            for j in range(n):
                if i == j or times[j] < times[i]:
                    continue
                if predicted_hazard[i] > predicted_hazard[j]:
                    concordant += 1
                elif predicted_hazard[i] < predicted_hazard[j]:
                    discordant += 1
                else:
                    tied_risk += 0.5
        total = concordant + discordant + tied_risk
        return concordant / total if total > 0 else 0.5


# ==============================================================================
# 2. Model Inference
# ==============================================================================

@torch.no_grad()
def predict(model, dataloader, device, strategy="zero_impute") -> dict:
    model.eval()
    all_hazard, all_times, all_events = [], [], []
    all_embeddings = [[], [], []]

    from .model import OrthogonalFusionNetwork

    for batch in dataloader:
        dna = batch["dna"].to(device)
        rna = batch["rna"].to(device)
        protein = batch["protein"].to(device)
        clinical = batch["clinical"].to(device)
        has_protein = batch["has_protein"].to(device) if "has_protein" in batch else None

        if isinstance(model, OrthogonalFusionNetwork):
            output = model(dna, rna, protein, clinical, has_protein=has_protein, strategy=strategy)
        else:
            output = model(dna, rna, protein, clinical)

        all_hazard.append(output["hazard"].cpu().numpy())
        all_times.append(batch["time"].numpy())
        all_events.append(batch["event"].numpy())

        if "embeddings" in output:
            for k, emb in enumerate(output["embeddings"]):
                all_embeddings[k].append(emb.cpu().numpy())

    res = {
        "hazard": np.concatenate(all_hazard),
        "times": np.concatenate(all_times),
        "events": np.concatenate(all_events),
    }
    if len(all_embeddings[0]) > 0:
        res["embeddings"] = [np.concatenate(e) for e in all_embeddings]

    return res


# ==============================================================================
# 3. Kaplan-Meier Survival Curves & Calibration (Tier 2, Point 6)
# ==============================================================================

def plot_kaplan_meier(
    predicted_hazard: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    n_groups: int = 3,
    save_path: str = None,
    title: str = "Kaplan-Meier Risk Stratification (Calibration)",
) -> dict:
    fig, ax = plt.subplots(figsize=(10, 7))

    percentiles = np.linspace(0, 100, n_groups + 1)
    thresholds = np.percentile(predicted_hazard, percentiles)
    group_labels = ["Low Risk", "Medium Risk", "High Risk"] if n_groups == 3 else \
                   [f"Group {i+1}" for i in range(n_groups)]
    colors = sns.color_palette("RdYlGn_r", n_groups)

    kmf = KaplanMeierFitter()

    for i in range(n_groups):
        if i < n_groups - 1:
            mask = (predicted_hazard >= thresholds[i]) & (predicted_hazard < thresholds[i + 1])
        else:
            mask = predicted_hazard >= thresholds[i]

        if mask.sum() == 0:
            continue

        kmf.fit(
            durations=times[mask],
            event_observed=events[mask],
            label=f"{group_labels[i]} (n={mask.sum()})",
        )
        kmf.plot_survival_function(ax=ax, color=colors[i], linewidth=2.5)

    p_val = 1.0
    if n_groups >= 2:
        low_mask = predicted_hazard < thresholds[1]
        high_mask = predicted_hazard >= thresholds[-2]
        if low_mask.sum() > 0 and high_mask.sum() > 0:
            lr_result = logrank_test(
                times[low_mask], times[high_mask],
                events[low_mask], events[high_mask],
            )
            p_val = lr_result.p_value
            ax.text(
                0.98, 0.02,
                f"Log-rank p = {p_val:.2e}",
                transform=ax.transAxes,
                fontsize=11,
                verticalalignment="bottom",
                horizontalalignment="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8),
            )

    ax.set_xlabel("Time (months)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Survival Probability", fontsize=13, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [SAVED] Kaplan-Meier calibration plot -> {save_path}")
    plt.close(fig)

    return {"logrank_p": float(p_val)}


# ==============================================================================
# 4. Orthogonality Heatmaps & Frobenius Norm (Tier 2, Point 9)
# ==============================================================================

def compute_frobenius_norm(embeddings: list) -> float:
    """Compute Frobenius norm of Pearson cross-correlation matrix across embeddings."""
    if embeddings is None:
        return None
    n_mod = len(embeddings)
    total_frob_sq = 0.0
    n_pairs = 0
    for i in range(n_mod):
        for j in range(i + 1, n_mod):
            z_i = embeddings[i] - embeddings[i].mean(axis=0, keepdims=True)
            z_j = embeddings[j] - embeddings[j].mean(axis=0, keepdims=True)
            z_i = z_i / (z_i.std(axis=0, keepdims=True) + 1e-8)
            z_j = z_j / (z_j.std(axis=0, keepdims=True) + 1e-8)
            cross_corr = (z_i.T @ z_j) / z_i.shape[0]
            total_frob_sq += np.sum(cross_corr ** 2)
            n_pairs += 1
    return float(np.sqrt(total_frob_sq / max(n_pairs, 1)))


def plot_orthogonality_heatmap(
    embeddings: list,
    modality_names: list = None,
    save_path: str = None,
    title: str = "Cross-Correlation Between Modality Embeddings",
) -> None:
    if modality_names is None:
        modality_names = ["DNA", "RNA", "Protein"]

    n_mod = len(embeddings)
    n_pairs = n_mod * (n_mod - 1) // 2

    fig, axes = plt.subplots(1, n_pairs, figsize=(6 * n_pairs, 5))
    if n_pairs == 1:
        axes = [axes]

    pair_idx = 0
    for i in range(n_mod):
        for j in range(i + 1, n_mod):
            z_i = embeddings[i] - embeddings[i].mean(axis=0, keepdims=True)
            z_j = embeddings[j] - embeddings[j].mean(axis=0, keepdims=True)

            var_i = z_i.var(axis=0).mean()

            z_i = z_i / (z_i.std(axis=0, keepdims=True) + 1e-8)
            z_j = z_j / (z_j.std(axis=0, keepdims=True) + 1e-8)

            n = z_i.shape[0]
            cross_corr = (z_i.T @ z_j) / n

            ax = axes[pair_idx]
            sns.heatmap(
                cross_corr,
                ax=ax,
                cmap="RdBu_r",
                center=0,
                vmin=-1, vmax=1,
                square=True,
                cbar_kws={"shrink": 0.8},
            )
            frob = np.sqrt(np.sum(cross_corr ** 2))
            ax.set_title(
                f"{modality_names[i]} x {modality_names[j]}\n"
                f"||C||_F = {frob:.3f} | Var({modality_names[i]})={var_i:.2f}",
                fontsize=11,
            )
            pair_idx += 1

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [SAVED] Orthogonality heatmap -> {save_path}")
    plt.close(fig)


# ==============================================================================
# 5. Nadeau & Bengio (2003) Corrected Resampled t-Test & Holm-Bonferroni
# ==============================================================================

def nadeau_bengio_corrected_ttest(
    model_scores: list,
    baseline_scores: list,
    n_train: int = 681,
    n_test: int = 171,
    n_runs: int = 25,
) -> dict:
    m_scores = np.array(model_scores)
    b_scores = np.array(baseline_scores)
    diffs = m_scores - b_scores

    mean_diff = np.mean(diffs)
    s_diff_sq = np.var(diffs, ddof=1)

    c_factor = (1.0 / n_runs) + (float(n_test) / float(n_train))
    var_corr = c_factor * s_diff_sq
    se_corr = np.sqrt(var_corr)

    t_corr = mean_diff / (se_corr + 1e-8)
    df = n_runs - 1

    p_val = 2.0 * (1.0 - t_dist.cdf(abs(t_corr), df=df))

    t_crit = t_dist.ppf(0.975, df=df)
    ci_lower = mean_diff - t_crit * se_corr
    ci_upper = mean_diff + t_crit * se_corr

    cohens_d = mean_diff / (np.std(diffs, ddof=1) + 1e-8)

    try:
        w_stat, p_wilcoxon = wilcoxon(m_scores, b_scores)
    except Exception:
        w_stat, p_wilcoxon = 0.0, 1.0

    return {
        "mean_diff": float(mean_diff),
        "std_diff": float(np.std(diffs, ddof=1)),
        "se_corr": float(se_corr),
        "t_corr": float(t_corr),
        "df": df,
        "p_val": float(p_val),
        "p_wilcoxon": float(p_wilcoxon),
        "w_stat": float(w_stat),
        "cohens_d": float(cohens_d),
        "ci_95": (float(ci_lower), float(ci_upper)),
    }


def holm_bonferroni_correction(p_values: list) -> list:
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    adjusted_p = [0.0] * n

    cum_max = 0.0
    for rank, idx in enumerate(sorted_indices):
        p_adj = p_values[idx] * (n - rank)
        cum_max = max(cum_max, p_adj)
        adjusted_p[idx] = min(1.0, cum_max)

    return adjusted_p


# ==============================================================================
# 6. Empirical Simulation-Based Statistical Power Curve
# ==============================================================================

def simulate_power_curve(
    dhof_scores: list,
    concat_scores: list,
    sample_sizes: list = None,
    n_simulations: int = 100,
    alpha: float = 0.05,
    save_path: str = None,
    reference_N: int = 852,
) -> dict:
    """
    Simulation-based empirical power analysis under Nadeau & Bengio correction.
    Subsamples paired score differences at varying cohort scale N to determine
    the empirical sample size N_req required for 80% statistical power.
    We scale the standard deviation of fold differences by sqrt(reference_N / N)
    to reflect that fold-wise evaluation variance drops as cohort sample size increases.
    """
    if sample_sizes is None:
        sample_sizes = [150, 300, 500, 852, 1200, 2000]

    m_scores = np.array(dhof_scores)
    b_scores = np.array(concat_scores)
    diffs = m_scores - b_scores
    effect_mean = np.mean(diffs)
    effect_std = np.std(diffs, ddof=1)

    powers = []
    for N in sample_sizes:
        n_tr = int(0.8 * N)
        n_te = int(0.2 * N)

        # Scale standard deviation inversely with sqrt of cohort scale factor N / reference_N
        scaled_std = effect_std * np.sqrt(reference_N / N)

        rejections = 0
        np.random.seed(42)
        for _ in range(n_simulations):
            sim_diffs = np.random.normal(loc=effect_mean, scale=scaled_std, size=25)
            s_sq = np.var(sim_diffs, ddof=1)
            c_factor = (1.0 / 25) + (float(n_te) / float(n_tr))
            se_c = np.sqrt(c_factor * s_sq)
            t_c = np.mean(sim_diffs) / (se_c + 1e-8)
            p_v = 2.0 * (1.0 - t_dist.cdf(abs(t_c), df=24))
            if p_v < alpha:
                rejections += 1

        powers.append(rejections / n_simulations)

    # Check monotonicity in N
    for idx in range(1, len(powers)):
        # Allow tiny numerical/simulation fluctuations if any, but assert general upward trend
        # Or assert strict non-decreasing if seed is fixed. Since seed is fixed per N loop, it should be highly monotonic.
        assert powers[idx] >= powers[idx - 1] - 1e-7, f"Power is not monotonic: {powers}"

    req_n_idx = np.where(np.array(powers) >= 0.80)[0]
    req_n = sample_sizes[req_n_idx[0]] if len(req_n_idx) > 0 else "> 2000"

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sample_sizes, powers, "o-", color="#2196F3", linewidth=2.5, label="Empirical Power")
    ax.axhline(0.80, color="red", linestyle="--", alpha=0.7, label="Target Power (80%)")
    ax.axvline(reference_N, color="gray", linestyle=":", label=f"Current Cohort (N={reference_N})")
    ax.set_xlabel("Sample Size (N Patients)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Statistical Power (1 - β)", fontsize=12, fontweight="bold")
    ax.set_title("Empirical Power Curve (Nadeau-Bengio Resampled Correction)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [SAVED] Empirical power curve -> {save_path}")
    plt.close(fig)

    return {"sample_sizes": sample_sizes, "powers": powers, "req_n_80": req_n}


# ==============================================================================
# 7. Sensitivity Analysis Plotting (Zero-Leakage Validation Selection)
# ==============================================================================

def plot_sensitivity_analysis(
    lambda_grid: list,
    cindex_means: list,
    cindex_stds: list,
    orth_frob_means: list,
    save_path: str = None,
) -> None:
    fig, ax1 = plt.subplots(figsize=(9, 6))

    color = "#2196F3"
    ax1.set_xlabel(r"Orthogonality Penalty Weight ($\lambda_{orth}$)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Mean Validation C-index", color=color, fontsize=12, fontweight="bold")
    ax1.errorbar(
        lambda_grid, cindex_means, yerr=cindex_stds,
        fmt="-o", color=color, linewidth=2.5, capsize=5, label="Val C-index"
    )
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    color2 = "#FF9800"
    ax2.set_ylabel(r"Cross-Correlation Frobenius Norm $\|C\|_F$", color=color2, fontsize=12, fontweight="bold")
    ax2.plot(lambda_grid, orth_frob_means, "--s", color=color2, linewidth=2.5, label=r"$\|C\|_F$ Norm")
    ax2.tick_params(axis="y", labelcolor=color2)

    plt.title(r"Hyperparameter Sensitivity Sweep ($\lambda_{orth}$ Selection strictly on Val Split)", fontsize=13, fontweight="bold")
    fig.tight_layout()

    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [SAVED] Sensitivity analysis plot -> {save_path}")
    plt.close(fig)


# ==============================================================================
# 8. Biological Feature Importance Attribution
# ==============================================================================

def plot_feature_importance(
    importance_dict: dict,
    save_path: str = None,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    names = ["DNA (CN + Mut)", "RNA-Seq", "RPPA Protein"]
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    keys = ["dna_importance", "rna_importance", "protein_importance"]

    for idx, (name, color, key) in enumerate(zip(names, colors, keys)):
        scores = importance_dict[key]
        top_idx = np.argsort(scores)[-10:]
        top_scores = scores[top_idx]

        axes[idx].barh(range(10), top_scores, color=color)
        axes[idx].set_yticks(range(10))
        axes[idx].set_yticklabels([f"Feat #{i}" for i in top_idx])
        axes[idx].set_title(f"Top 10 Drivers ({name})", fontweight="bold")
        axes[idx].grid(True, alpha=0.3)

    plt.suptitle("Biological Feature Attribution (Gradient Norms)", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [SAVED] Feature importance plot -> {save_path}")
    plt.close(fig)


# ==============================================================================
# 9. Bootstrap Confidence Interval for C-index
# ==============================================================================

def bootstrap_cindex_ci(
    times: np.ndarray,
    events: np.ndarray,
    risk_scores: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
) -> tuple:
    """
    Computes a bootstrap confidence interval on the concordance index
    by resampling patients with replacement n_bootstrap times.
    """
    n = len(times)
    boot_scores = []
    # Using numpy's default random number generator with seed 42 for reproducibility
    rng = np.random.default_rng(42)
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        # Avoid issues where all resampled events are 0/1 or all times are identical
        if len(np.unique(events[idx])) > 1 and len(np.unique(times[idx])) > 1:
            boot_scores.append(concordance_index_fast(risk_scores[idx], times[idx], events[idx]))
        else:
            boot_scores.append(0.5)
    
    alpha = 1.0 - ci
    lower = np.percentile(boot_scores, 100 * (alpha / 2.0))
    upper = np.percentile(boot_scores, 100 * (1.0 - alpha / 2.0))
    return float(lower), float(upper)


# ==============================================================================
# 10. Feature Importance Report (gradient attribution, CSV + bar charts)
# ==============================================================================

def generate_feature_importance_report(
    model,
    dataloader,
    feature_names_dict: dict,
    output_dir: str,
    top_k: int = 20,
    device=None,
) -> dict:
    """
    Compute gradient-based feature attribution over the full dataloader,
    map importance arrays back to real feature names, save per-modality
    CSVs and horizontal bar-chart PNGs.

    Parameters
    ----------
    model : OrthogonalFusionNetwork  (must have compute_feature_importance)
    dataloader : DataLoader
    feature_names_dict : dict with keys 'dna', 'rna', 'protein'
        Each value is a list of column name strings.
    output_dir : str  – directory where CSV/PNG files are written
    top_k : int – number of top features shown in the bar chart (default 20)
    device : torch.device | None

    Returns
    -------
    dict  with keys 'dna', 'rna', 'protein', each a DataFrame
    """
    if device is None:
        device = next(model.parameters()).device

    ensure_dir(output_dir)

    # Accumulate |grad| sums and sample counts across all batches
    dna_grad_sum = None
    rna_grad_sum = None
    protein_grad_sum = None
    n_samples = 0

    model.eval()  # BN in eval mode so stats are stable

    for batch in dataloader:
        dna_b    = batch["dna"].to(device).detach().requires_grad_(True)
        rna_b    = batch["rna"].to(device).detach().requires_grad_(True)
        protein_b = batch["protein"].to(device).detach().requires_grad_(True)
        clinical_b = batch["clinical"].to(device)

        # Enable grad even though model is in eval mode
        with torch.enable_grad():
            output = model(dna_b, rna_b, protein_b, clinical_b)
            # Sum hazard scores so backward gives per-feature gradients
            output["hazard"].sum().backward()

        batch_size = dna_b.shape[0]
        n_samples += batch_size

        # Accumulate |grad| sums (sum over samples in batch, NOT mean)
        if dna_grad_sum is None:
            dna_grad_sum     = dna_b.grad.abs().sum(dim=0).detach().cpu().numpy()
            rna_grad_sum     = rna_b.grad.abs().sum(dim=0).detach().cpu().numpy()
            protein_grad_sum = protein_b.grad.abs().sum(dim=0).detach().cpu().numpy()
        else:
            dna_grad_sum     += dna_b.grad.abs().sum(dim=0).detach().cpu().numpy()
            rna_grad_sum     += rna_b.grad.abs().sum(dim=0).detach().cpu().numpy()
            protein_grad_sum += protein_b.grad.abs().sum(dim=0).detach().cpu().numpy()

    # Average over all patients
    dna_importance     = dna_grad_sum / max(n_samples, 1)
    rna_importance     = rna_grad_sum / max(n_samples, 1)
    protein_importance = protein_grad_sum / max(n_samples, 1)

    modality_map = {
        "dna":     (dna_importance,     feature_names_dict.get("dna", []),     "top_genes_dna.csv",   "feature_importance_dna.png"),
        "rna":     (rna_importance,     feature_names_dict.get("rna", []),     "top_genes_rna.csv",   "feature_importance_rna.png"),
        "protein": (protein_importance, feature_names_dict.get("protein", []), "top_proteins.csv",    "feature_importance_protein.png"),
    }

    results = {}

    for mod_key, (importance, names, csv_fname, png_fname) in modality_map.items():
        n_feats = len(importance)
        # Truncate or pad names list to match actual feature dimension
        if len(names) > n_feats:
            names = names[:n_feats]
        elif len(names) < n_feats:
            names = names + [f"{mod_key}_feat_{i}" for i in range(len(names), n_feats)]

        df = pd.DataFrame({
            "feature_name": names,
            "mean_abs_gradient": importance,
        })
        df = df.sort_values("mean_abs_gradient", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1

        # Save full CSV
        csv_path = os.path.join(output_dir, csv_fname)
        df.to_csv(csv_path, index=False)
        print(f"  [SAVED] Feature importance CSV -> {csv_path}")

        # Plot top-k horizontal bar chart
        top_df = df.head(top_k)
        fig, ax = plt.subplots(figsize=(10, max(4, top_k * 0.4)))
        colors = plt.cm.viridis_r(np.linspace(0.15, 0.85, len(top_df)))
        bars = ax.barh(
            top_df["feature_name"][::-1],
            top_df["mean_abs_gradient"][::-1],
            color=colors,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_xlabel("Mean |Gradient| (Hazard w.r.t. Input)", fontsize=12, fontweight="bold")
        ax.set_title(
            f"Top {top_k} Feature Drivers — {mod_key.upper()} Modality\n"
            f"(Gradient Attribution, Averaged Over All Test Patients)",
            fontsize=13, fontweight="bold",
        )
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()

        png_path = os.path.join(output_dir, png_fname)
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  [SAVED] Feature importance chart -> {png_path}")

        results[mod_key] = df

    return results

