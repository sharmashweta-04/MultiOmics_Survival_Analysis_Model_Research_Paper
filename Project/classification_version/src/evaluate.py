"""
evaluate.py — Evaluation metrics and visualization for multi-omics
mortality classification.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, f1_score, confusion_matrix,
    accuracy_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from .utils import ensure_dir


def compute_classification_metrics(
    predicted_probs: np.ndarray,
    events: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    predicted_labels = (predicted_probs >= threshold).astype(int)

    try:
        auc_roc = roc_auc_score(events, predicted_probs)
    except ValueError:
        auc_roc = 0.5

    auc_pr = average_precision_score(events, predicted_probs)
    f1 = f1_score(events, predicted_labels, zero_division=0)
    acc = accuracy_score(events, predicted_labels)

    tn, fp, fn, tp = confusion_matrix(events, predicted_labels, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "f1": f1,
        "accuracy": acc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def bootstrap_auc(
    predicted_probs: np.ndarray,
    events: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> tuple:
    rng = np.random.RandomState(seed)
    aucs = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, len(events), len(events))
        if len(np.unique(events[indices])) < 2:
            continue
        aucs.append(roc_auc_score(events[indices], predicted_probs[indices]))

    aucs = np.array(aucs)
    return float(np.mean(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


@torch.no_grad()
def predict(model, dataloader, device) -> dict:
    model.eval()
    all_logits, all_events = [], []
    all_embeddings = [[], [], []]

    for batch in dataloader:
        dna = batch["dna"].to(device)
        rna = batch["rna"].to(device)
        protein = batch["protein"].to(device)
        clinical = batch["clinical"].to(device)

        output = model(dna, rna, protein, clinical)

        all_logits.append(output["logit"].cpu().numpy())
        all_events.append(batch["event"].numpy())

        for k, emb in enumerate(output["embeddings"]):
            all_embeddings[k].append(emb.cpu().numpy())

    logits = np.concatenate(all_logits)
    return {
        "probs": 1.0 / (1.0 + np.exp(-logits)),
        "logits": logits,
        "events": np.concatenate(all_events),
        "embeddings": [np.concatenate(e) for e in all_embeddings],
    }


def plot_roc_pr_curves(
    predicted_probs: np.ndarray,
    events: np.ndarray,
    save_path: str = None,
    title_prefix: str = "",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    fpr, tpr, _ = roc_curve(events, predicted_probs)
    auc_roc = roc_auc_score(events, predicted_probs)

    axes[0].plot(fpr, tpr, color="#2196F3", linewidth=2.5, label=f"DHOF (AUC = {auc_roc:.3f})")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", alpha=0.5, label="Random (AUC = 0.500)")
    axes[0].fill_between(fpr, tpr, alpha=0.1, color="#2196F3")
    axes[0].set_xlabel("False Positive Rate", fontsize=13)
    axes[0].set_ylabel("True Positive Rate", fontsize=13)
    axes[0].set_title(f"{title_prefix}ROC Curve", fontsize=14, fontweight="bold")
    axes[0].legend(fontsize=11, loc="lower right")
    axes[0].grid(True, alpha=0.3)

    precision, recall, _ = precision_recall_curve(events, predicted_probs)
    auc_pr = average_precision_score(events, predicted_probs)
    baseline_pr = events.mean()

    axes[1].plot(recall, precision, color="#4CAF50", linewidth=2.5, label=f"DHOF (AP = {auc_pr:.3f})")
    axes[1].axhline(y=baseline_pr, color="gray", linestyle="--", alpha=0.5, label=f"Random (AP = {baseline_pr:.3f})")
    axes[1].fill_between(recall, precision, alpha=0.1, color="#4CAF50")
    axes[1].set_xlabel("Recall", fontsize=13)
    axes[1].set_ylabel("Precision", fontsize=13)
    axes[1].set_title(f"{title_prefix}Precision-Recall Curve", fontsize=14, fontweight="bold")
    axes[1].legend(fontsize=11, loc="upper right")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [SAVED] ROC + PR curves -> {save_path}")
    plt.close(fig)


def plot_confusion_matrix(
    predicted_probs: np.ndarray,
    events: np.ndarray,
    threshold: float = 0.5,
    save_path: str = None,
    title: str = "Confusion Matrix",
) -> None:
    predicted_labels = (predicted_probs >= threshold).astype(int)
    cm = confusion_matrix(events, predicted_labels, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Alive", "Dead"],
        yticklabels=["Alive", "Dead"],
        ax=ax, cbar_kws={"shrink": 0.8},
        annot_kws={"size": 16},
    )
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("Actual", fontsize=13)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [SAVED] Confusion matrix -> {save_path}")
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
            z_i = z_i / (z_i.std(axis=0, keepdims=True) + 1e-8)
            z_j = z_j / (z_j.std(axis=0, keepdims=True) + 1e-8)

            n = z_i.shape[0]
            cross_corr = (z_i.T @ z_j) / n

            ax = axes[pair_idx]
            sns.heatmap(
                cross_corr, ax=ax, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, cbar_kws={"shrink": 0.8},
            )
            frob = np.sqrt(np.sum(cross_corr ** 2))
            ax.set_title(f"{modality_names[i]} x {modality_names[j]}\n||C||_F = {frob:.3f}", fontsize=12)
            pair_idx += 1

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [SAVED] Orthogonality heatmap -> {save_path}")
    plt.close(fig)


def plot_training_curves(history: dict, save_path: str = None) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train Total", linewidth=2, color="#2196F3")
    axes[0].plot(epochs, history["val_loss"], label="Val Total", linewidth=2, color="#F44336", linestyle="--")
    axes[0].set_title("Total Loss", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_focal"], label="Focal Loss", linewidth=2, color="#4CAF50")
    axes[1].plot(epochs, history["train_orth"], label="Orth Loss", linewidth=2, color="#FF9800")
    axes[1].set_title("Component Losses", fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, history["val_auc"], label="Val AUC-ROC", linewidth=2, color="#9C27B0")
    axes[2].set_title("AUC-ROC", fontweight="bold")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        ensure_dir("/".join(save_path.replace("\\", "/").split("/")[:-1]))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [SAVED] Training curves -> {save_path}")
    plt.close(fig)


def run_baselines(
    train_features: dict,
    val_features: dict,
    train_events: np.ndarray,
    val_events: np.ndarray,
    seed: int = 42,
) -> dict:
    train_all = np.concatenate([
        train_features["dna"], train_features["rna"],
        train_features["protein"], train_features["clinical"]
    ], axis=1)
    val_all = np.concatenate([
        val_features["dna"], val_features["rna"],
        val_features["protein"], val_features["clinical"]
    ], axis=1)

    baselines = {}

    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed, C=0.1)
    lr.fit(train_all, train_events)
    lr_probs = lr.predict_proba(val_all)[:, 1]
    baselines["LR (All)"] = compute_classification_metrics(lr_probs, val_events)

    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=seed, max_depth=10)
    rf.fit(train_all, train_events)
    rf_probs = rf.predict_proba(val_all)[:, 1]
    baselines["RF (All)"] = compute_classification_metrics(rf_probs, val_events)

    for name, train_mod, val_mod in [
        ("LR (DNA)", train_features["dna"], val_features["dna"]),
        ("LR (RNA)", train_features["rna"], val_features["rna"]),
        ("LR (Protein)", train_features["protein"], val_features["protein"]),
    ]:
        lr_mod = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed, C=0.1)
        lr_mod.fit(train_mod, train_events)
        mod_probs = lr_mod.predict_proba(val_mod)[:, 1]
        baselines[name] = compute_classification_metrics(mod_probs, val_events)

    return baselines


def run_full_evaluation(
    model, val_loader, device, config: dict, output_dir: str = "results", fold: int = None, history: dict = None,
    train_features: dict = None, val_features: dict = None, train_events: np.ndarray = None, val_events: np.ndarray = None
) -> dict:
    ensure_dir(output_dir)
    suffix = f"_fold{fold}" if fold is not None else ""

    results = predict(model, val_loader, device)
    metrics = compute_classification_metrics(results["probs"], results["events"])
    auc_mean, auc_lower, auc_upper = bootstrap_auc(results["probs"], results["events"])
    metrics["auc_roc_ci"] = (auc_lower, auc_upper)

    print(f"\n  Validation AUC-ROC: {metrics['auc_roc']:.4f} [{auc_lower:.4f}, {auc_upper:.4f}]")

    roc_pr_path = f"{output_dir}/roc_pr_curves{suffix}.png"
    plot_roc_pr_curves(results["probs"], results["events"], save_path=roc_pr_path)

    cm_path = f"{output_dir}/confusion_matrix{suffix}.png"
    plot_confusion_matrix(results["probs"], results["events"], save_path=cm_path)

    orth_path = f"{output_dir}/orthogonality{suffix}.png"
    plot_orthogonality_heatmap(results["embeddings"], modality_names=model.get_modality_names(), save_path=orth_path)

    curve_path = None
    if history is not None:
        curve_path = f"{output_dir}/training_curves{suffix}.png"
        plot_training_curves(history, save_path=curve_path)

    baseline_results = None
    if all(x is not None for x in [train_features, val_features, train_events, val_events]):
        baseline_results = run_baselines(train_features, val_features, train_events, val_events, seed=config["data"]["random_seed"])

    return {
        "metrics": metrics,
        "roc_pr_path": roc_pr_path,
        "confusion_matrix_path": cm_path,
        "orthogonality_path": orth_path,
        "training_curves_path": curve_path,
        "baseline_results": baseline_results,
    }
