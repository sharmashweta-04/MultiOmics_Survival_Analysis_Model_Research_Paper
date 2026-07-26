"""
Smoke test: Verify 3-way split survival analysis pipeline runs end-to-end.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from src.utils import load_config, set_seed, get_device, print_model_summary
from src.data_pipeline import load_and_separate, prepare_fold_data_3way, build_dataloaders, print_data_summary
from src.model import build_model
from src.losses import CombinedLoss
from src.evaluate import predict, concordance_index_fast


def smoke_test():
    print("=" * 60)
    print("SMOKE TEST - 5 epochs, 1 fold, 3-way Train/Val/Test pipeline")
    print("=" * 60)

    config = load_config("configs/default_config.yaml")
    set_seed(config["data"]["random_seed"])
    device = get_device()

    data_info = load_and_separate(config["data"]["data_path"], config)
    print_data_summary(data_info)

    df = data_info["df"]
    n = len(df)
    indices = np.arange(n)
    np.random.shuffle(indices)

    train_idx = indices[:int(0.7 * n)]
    val_idx = indices[int(0.7 * n):int(0.85 * n)]
    test_idx = indices[int(0.85 * n):]

    train_dataset, val_dataset, test_dataset = prepare_fold_data_3way(
        data_info, config, train_idx, val_idx, test_idx
    )
    train_loader, val_loader, test_loader = build_dataloaders(
        train_dataset, val_dataset, test_dataset, batch_size=config["training"]["batch_size"]
    )

    dna_dim = train_dataset.dna.shape[1]
    rna_dim = train_dataset.rna.shape[1]
    protein_dim = train_dataset.protein.shape[1]
    clinical_dim = train_dataset.clinical.shape[1]

    model = build_model(config, dna_dim, rna_dim, protein_dim, clinical_dim).to(device)
    print_model_summary(model)

    criterion = CombinedLoss(
        lambda_orth=config["training"]["lambda_orth"],
        lambda_var=config["training"]["lambda_var"],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    for epoch in range(1, 6):
        model.train()
        for b in train_loader:
            optimizer.zero_grad()
            out = model(b["dna"].to(device), b["rna"].to(device), b["protein"].to(device), b["clinical"].to(device))
            losses = criterion(out["hazard"], b["time"].to(device), b["event"].to(device), out["embeddings"])
            losses["total"].backward()
            optimizer.step()

        val_res = predict(model, val_loader, device)
        val_ci = concordance_index_fast(val_res["hazard"], val_res["times"], val_res["events"])
        print(f"  Epoch {epoch}: Val C-index = {val_ci:.4f}")

    test_res = predict(model, test_loader, device)
    test_ci = concordance_index_fast(test_res["hazard"], test_res["times"], test_res["events"])
    print(f"\nHeld-Out Test C-index: {test_ci:.4f}")
    print("SMOKE TEST PASSED [OK]")


if __name__ == "__main__":
    smoke_test()
