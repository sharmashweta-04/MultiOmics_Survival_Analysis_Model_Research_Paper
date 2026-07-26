"""
evaluate.py — Evaluation metrics and visualization for survival analysis.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

from .utils import ensure_dir


def concordance_index(
    predicted_hazard: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> float:
    n = len(predicted_hazard)
    concordant = 0
    discordant = 0
    tied_risk = 0

    for i in range(n):
        if events[i] == 0:
            continue

        for j in range(n):
            if i == j:
                continue
            if times[j] < times[i]:
                continue

            if predicted_hazard[i] > predicted_hazard[j]:
                concordant += 1
            elif predicted_hazard[i] < predicted_hazard[j]:
                discordant += 1
            else:
                tied_risk += 0.5

    total = concordant + discordant + tied_risk
    if total == 0:
        return 0.5

    return concordant / total


def concordance_index_fast(
    predicted_hazard: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> float:
    try:
        from lifelines.utils import concordance_index as lifelines_ci
        return lifelines_ci(times, -predicted_hazard, events)
    except ImportError:
        return concordance_index(predicted_hazard, times, events)


@torch.no_grad()
def predict(model, dataloader, device) -> dict:
    model.eval()
    all_hazard, all_times, all_events = [], [], []
    all_embeddings = [[], [], []]

    for batch in dataloader:
        dna = batch["dna"].to(device)
        rna = batch["rna"].to(device)
        protein = batch["protein"].to(device)

        output = model(dna, rna, protein)

        all_hazard.append(output["hazard"].cpu().numpy())
        all_times.append(batch["time"].numpy())
        all_events.append(batch["event"].numpy())

        for k, emb in enumerate(output["embeddings"]):
            all_embeddings[k].append(emb.cpu().numpy())

    return {
        "hazard": np.concatenate(all_hazard),
        "times": np.concatenate(all_times),
        "events": np.concatenate(all_events),
        "embeddings": [np.concatenate(e) for e in all_embeddings],
    }


def plot_kaplan_meier(
    predicted_hazard: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    n_groups: int = 3,
    save_path: str = None,
    title: str = "Kaplan-Meier Survival Curves by Predicted Risk Group",
) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))

    percentiles = np.linspace(0, 100, n_groups + 1)
    thresholds = np.percentile(predicted_hazard, percentiles)
    group_labels = ["Low Risk", "Medium Risk", "High Risk"] if n_groups == 3 else [f"Group {i+1}" for i in range(n_groups)]
    colors = sns.color_palette("RdYlGn_r", n_groups)

    kmf = KaplanMeierFitter()

    for i in range(n_groups):
        if i < n_groups - 1:
            mask = (predicted_hazard >= thresholds[i]) & (predicted_hazard < thresholds[i + 1])
        else:
            mask = predicted_hazard >= thresholds[i]

        if mask.sum() == 0:
            continue

        kmf.fit(durations=times[mask], event_observed=events[mask], label=f"{group_labels[i]} (n={mask.sum()})")
        kmf.plot_survival_function(ax=ax, color=colors[i], linewidth=2)

    if n_groups >= 2:
        low_mask = predicted_hazard < thresholds[1]
        high_mask = predicted_hazard >= thresholds[-2]
        if low_mask.sum() > 0 and high_mask.sum() > 0:
            lr_result = logrank_test(times[low_mask], times[high_mask], events[low_mask], events[high_mask])
            ax.text(0.98, 0.02, f"Log-rank p = {lr_result.p_value:.2e}", transform=ax.transAxes, fontsize=11, verticalalignment="bottom", horizontalalignment="right", bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7))

    ax.set_xlabel("Time (months)", fontsize=13)
    ax.set_ylabel("Survival Probability", fontsize=13)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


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

            n = z_i.shape[0]
            cross_corr = (z_i.T @ z_j) / (n * z_i.std() * z_j.std() + 1e-8)

            ax = axes[pair_idx]
            sns.heatmap(cross_corr, ax=ax, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, cbar_kws={"shrink": 0.8})
            frob = np.sqrt(np.sum(cross_corr ** 2))
            ax.set_title(f"{modality_names[i]} x {modality_names[j]}\n||C||_F = {frob:.3f}", fontsize=12)
            pair_idx += 1

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: dict, save_path: str = None) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train Total", linewidth=2, color="#2196F3")
    axes[0].plot(epochs, history["val_loss"], label="Val Total", linewidth=2, color="#F44336", linestyle="--")
    axes[0].set_title("Total Loss", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_cox"], label="Cox Loss", linewidth=2, color="#4CAF50")
    axes[1].plot(epochs, history["train_orth"], label="Orth Loss", linewidth=2, color="#FF9800")
    axes[1].set_title("Component Losses", fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, history["val_cindex"], label="Val C-index", linewidth=2, color="#9C27B0")
    axes[2].set_title("C-index", fontweight="bold")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_full_evaluation(
    model, val_loader, device, config: dict, output_dir: str = "results", fold: int = None, history: dict = None
) -> dict:
    ensure_dir(output_dir)
    suffix = f"_fold{fold}" if fold is not None else ""

    results = predict(model, val_loader, device)
    cindex = concordance_index_fast(results["hazard"], results["times"], results["events"])
    print(f"\n  Validation C-index: {cindex:.4f}")

    km_path = f"{output_dir}/kaplan_meier{suffix}.png"
    plot_kaplan_meier(results["hazard"], results["times"], results["events"], n_groups=config["evaluation"]["n_risk_groups"], save_path=km_path)

    orth_path = f"{output_dir}/orthogonality{suffix}.png"
    plot_orthogonality_heatmap(results["embeddings"], modality_names=model.get_modality_names(), save_path=orth_path)

    curve_path = None
    if history is not None:
        curve_path = f"{output_dir}/training_curves{suffix}.png"
        plot_training_curves(history, save_path=curve_path)

    return {
        "cindex": cindex,
        "kaplan_meier_path": km_path,
        "orthogonality_path": orth_path,
        "training_curves_path": curve_path,
    }
