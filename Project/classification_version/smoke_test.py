"""
Smoke test: Verify classification pipeline runs end-to-end for 5 epochs on 1 fold.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from sklearn.metrics import roc_auc_score
from src.utils import load_config, set_seed, get_device, print_model_summary
from src.data_pipeline import load_and_separate, prepare_fold_data, build_dataloaders, print_data_summary
from src.model import build_model
from src.losses import CombinedLoss
from src.evaluate import predict, compute_classification_metrics


def smoke_test():
    print("=" * 60)
    print("SMOKE TEST - 5 epochs, 1 fold, classification pipeline")
    print("=" * 60)

    config = load_config("configs/default_config.yaml")
    set_seed(config["data"]["random_seed"])
    device = get_device()

    data_info = load_and_separate(config["data"]["data_path"], config)
    print_data_summary(data_info)

    df = data_info["df"]
    events = df[data_info["event_col"]].values

    n = len(df)
    indices = np.arange(n)
    np.random.shuffle(indices)
    split = int(0.8 * n)
    train_idx, val_idx = indices[:split], indices[split:]

    train_dataset, val_dataset = prepare_fold_data(data_info, config, train_idx, val_idx)
    train_loader, val_loader = build_dataloaders(
        train_dataset, val_dataset, batch_size=config["training"]["batch_size"]
    )

    dna_dim = len(data_info["modality_cols"]["cn"]) + len(data_info["modality_cols"]["mutation"])
    rna_dim = len(data_info["modality_cols"]["rna"])
    protein_dim = len(data_info["modality_cols"]["protein"])
    clinical_dim = len(data_info["clinical_cols"])

    model = build_model(config, dna_dim, rna_dim, protein_dim, clinical_dim).to(device)
    print_model_summary(model)

    focal_cfg = config["training"]["focal_loss"]
    criterion = CombinedLoss(
        lambda_orth=config["training"]["lambda_orth"],
        focal_alpha=focal_cfg["alpha"],
        focal_gamma=focal_cfg["gamma"],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    for epoch in range(1, 6):
        model.train()
        for b in train_loader:
            optimizer.zero_grad()
            out = model(
                b["dna"].to(device), b["rna"].to(device),
                b["protein"].to(device), b["clinical"].to(device)
            )
            losses = criterion(out["logit"], b["event"].to(device), out["embeddings"])
            losses["total"].backward()
            optimizer.step()

        results = predict(model, val_loader, device)
        auc = roc_auc_score(results["events"], results["probs"])
        print(f"  Epoch {epoch}: Val AUC-ROC = {auc:.4f}")

    print("SMOKE TEST PASSED [OK]")


if __name__ == "__main__":
    smoke_test()
