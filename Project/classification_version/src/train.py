"""
train.py — Training loop with K-fold cross-validation for the Orthogonal
Fusion Network (binary mortality classification).
"""

import os
import time
import argparse
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .utils import load_config, set_seed, get_device, ensure_dir, print_model_summary
from .data_pipeline import (
    load_and_separate, prepare_fold_data, build_dataloaders,
    get_kfold_splitter, print_data_summary,
)
from .model import build_model
from .losses import CombinedLoss
from .evaluate import predict, run_full_evaluation


def train_one_epoch(model, dataloader, criterion, optimizer, device) -> dict:
    model.train()
    running = {"total": 0.0, "focal": 0.0, "orth": 0.0}
    n_batches = 0

    for batch in dataloader:
        dna = batch["dna"].to(device)
        rna = batch["rna"].to(device)
        protein = batch["protein"].to(device)
        clinical = batch["clinical"].to(device)
        events = batch["event"].to(device)

        optimizer.zero_grad()
        output = model(dna, rna, protein, clinical)
        losses = criterion(logits=output["logit"], events=events, embeddings=output["embeddings"])
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        for key in running:
            running[key] += losses[key].item()
        n_batches += 1

    for key in running:
        running[key] /= max(n_batches, 1)

    return running


@torch.no_grad()
def validate_one_epoch(model, dataloader, criterion, device) -> dict:
    model.eval()
    running = {"total": 0.0, "focal": 0.0, "orth": 0.0}
    n_batches = 0
    all_logits, all_events = [], []

    for batch in dataloader:
        dna = batch["dna"].to(device)
        rna = batch["rna"].to(device)
        protein = batch["protein"].to(device)
        clinical = batch["clinical"].to(device)
        events = batch["event"].to(device)

        output = model(dna, rna, protein, clinical)
        losses = criterion(logits=output["logit"], events=events, embeddings=output["embeddings"])

        for key in running:
            running[key] += losses[key].item()
        n_batches += 1

        all_logits.append(output["logit"].cpu().numpy())
        all_events.append(batch["event"].numpy())

    for key in running:
        running[key] /= max(n_batches, 1)

    all_logits = np.concatenate(all_logits)
    all_events = np.concatenate(all_events)
    all_probs = 1.0 / (1.0 + np.exp(-all_logits))

    try:
        auc = roc_auc_score(all_events, all_probs)
    except ValueError:
        auc = 0.5

    running["auc"] = auc
    return running


def train_kfold(config: dict) -> dict:
    device = get_device()
    set_seed(config["data"]["random_seed"])

    data_info = load_and_separate(config["data"]["data_path"], config)
    print_data_summary(data_info)

    df = data_info["df"]
    events = df[data_info["event_col"]].values

    kfold = get_kfold_splitter(config, events)
    n_folds = config["training"]["n_folds"]
    output_dir = config["evaluation"]["output_dir"]
    ensure_dir(output_dir)

    dna_dim = len(data_info["modality_cols"]["cn"]) + len(data_info["modality_cols"]["mutation"])
    rna_dim = len(data_info["modality_cols"]["rna"])
    protein_dim = len(data_info["modality_cols"]["protein"])
    clinical_dim = len(data_info["clinical_cols"])

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(np.zeros(len(df)), events)):
        print(f"\nFOLD {fold + 1}/{n_folds}")
        train_dataset, val_dataset = prepare_fold_data(data_info, config, train_idx, val_idx)
        train_loader, val_loader = build_dataloaders(
            train_dataset, val_dataset, batch_size=config["training"]["batch_size"]
        )

        model = build_model(config, dna_dim, rna_dim, protein_dim, clinical_dim).to(device)
        if fold == 0:
            print_model_summary(model)

        focal_cfg = config["training"]["focal_loss"]
        criterion = CombinedLoss(
            lambda_orth=config["training"]["lambda_orth"],
            focal_alpha=focal_cfg["alpha"],
            focal_gamma=focal_cfg["gamma"],
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=config["training"]["learning_rate"], weight_decay=config["training"]["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=config["training"]["scheduler"]["factor"], patience=config["training"]["scheduler"]["patience"], min_lr=config["training"]["scheduler"]["min_lr"]
        )

        history = {"train_loss": [], "val_loss": [], "train_focal": [], "train_orth": [], "val_auc": []}
        best_auc = 0.0
        patience_counter = 0
        best_model_path = f"{output_dir}/best_model_fold{fold}.pt"

        for epoch in range(1, config["training"]["epochs"] + 1):
            train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_metrics = validate_one_epoch(model, val_loader, criterion, device)
            scheduler.step(val_metrics["auc"])

            history["train_loss"].append(train_metrics["total"])
            history["val_loss"].append(val_metrics["total"])
            history["train_focal"].append(train_metrics["focal"])
            history["train_orth"].append(train_metrics["orth"])
            history["val_auc"].append(val_metrics["auc"])

            if val_metrics["auc"] > best_auc:
                best_auc = val_metrics["auc"]
                patience_counter = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                patience_counter += 1
                if patience_counter >= config["training"]["patience"]:
                    break

        model.load_state_dict(torch.load(best_model_path, weights_only=True))
        train_features = {
            "dna": train_dataset.dna.numpy(), "rna": train_dataset.rna.numpy(),
            "protein": train_dataset.protein.numpy(), "clinical": train_dataset.clinical.numpy(),
        }
        val_features = {
            "dna": val_dataset.dna.numpy(), "rna": val_dataset.rna.numpy(),
            "protein": val_dataset.protein.numpy(), "clinical": val_dataset.clinical.numpy(),
        }
        eval_results = run_full_evaluation(
            model, val_loader, device, config, output_dir=output_dir, fold=fold, history=history,
            train_features=train_features, val_features=val_features,
            train_events=train_dataset.events.numpy(), val_events=val_dataset.events.numpy()
        )

        fold_results.append({
            "fold": fold, "best_auc": best_auc, "eval_results": eval_results, "n_epochs": len(history["train_loss"])
        })

    all_aucs = [r["best_auc"] for r in fold_results]
    print(f"\nMean AUC-ROC: {np.mean(all_aucs):.4f} +/- {np.std(all_aucs):.4f}")

    return {
        "fold_results": fold_results,
        "mean_auc": np.mean(all_aucs),
        "std_auc": np.std(all_aucs),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Orthogonal Fusion Network for Mortality Classification")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    results = train_kfold(config)
    print(f"[DONE] Mean AUC-ROC: {results['mean_auc']:.4f}")


if __name__ == "__main__":
    main()
