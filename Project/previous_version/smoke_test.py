"""
Smoke test: Verify the full pipeline runs end-to-end for 5 epochs on 1 fold.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from src.utils import load_config, set_seed, get_device, print_model_summary
from src.data_pipeline import load_and_separate, prepare_fold_data, build_dataloaders, print_data_summary
from src.model import build_model
from src.losses import CombinedLoss
from src.evaluate import concordance_index_fast, predict

def smoke_test():
    print("=" * 60)
    print("SMOKE TEST - 5 epochs, 1 fold")
    print("=" * 60)

    config = load_config("configs/default_config.yaml")
    set_seed(config["data"]["random_seed"])
    device = get_device()

    # 1. Load data
    data_info = load_and_separate(config["data"]["data_path"], config)
    print_data_summary(data_info)

    df = data_info["df"]
    events = df[data_info["event_col"]].values

    # Use a simple 80/20 split for smoke test
    n = len(df)
    indices = np.arange(n)
    np.random.shuffle(indices)
    split = int(0.8 * n)
    train_idx, val_idx = indices[:split], indices[split:]

    print(f"\nTrain: {len(train_idx)} | Val: {len(val_idx)}")

    # 2. Prepare data
    train_dataset, val_dataset = prepare_fold_data(data_info, config, train_idx, val_idx)
    train_loader, val_loader = build_dataloaders(train_dataset, val_dataset, batch_size=64)

    # 3. Verify dataset shapes
    batch = next(iter(train_loader))
    print(f"\n--- Batch shapes ---")
    for k, v in batch.items():
        print(f"  {k:>10s}: {tuple(v.shape)}")

    # 4. Build model
    dna_dim = len(data_info["modality_cols"]["cn"]) + len(data_info["modality_cols"]["mutation"])
    rna_dim = len(data_info["modality_cols"]["rna"])
    protein_dim = len(data_info["modality_cols"]["protein"])

    model = build_model(config, dna_dim, rna_dim, protein_dim).to(device)
    print_model_summary(model)

    # 5. Verify forward pass
    output = model(
        batch["dna"].to(device),
        batch["rna"].to(device),
        batch["protein"].to(device),
    )
    print(f"\n--- Forward pass output shapes ---")
    print(f"  hazard:     {tuple(output['hazard'].shape)}")
    print(f"  z_dna:      {tuple(output['z_dna'].shape)}")
    print(f"  z_rna:      {tuple(output['z_rna'].shape)}")
    print(f"  z_protein:  {tuple(output['z_protein'].shape)}")

    # 6. Train for 5 epochs
    criterion = CombinedLoss(lambda_orth=config["training"]["lambda_orth"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    print(f"\n--- Training 5 epochs ---")
    for epoch in range(1, 6):
        model.train()
        epoch_loss = {"total": 0, "cox": 0, "orth": 0}
        n_batches = 0

        for b in train_loader:
            optimizer.zero_grad()
            out = model(b["dna"].to(device), b["rna"].to(device), b["protein"].to(device))
            losses = criterion(out["hazard"], b["time"].to(device), b["event"].to(device), out["embeddings"])
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            for k in epoch_loss:
                epoch_loss[k] += losses[k].item()
            n_batches += 1

        for k in epoch_loss:
            epoch_loss[k] /= n_batches

        # Validation C-index
        results = predict(model, val_loader, device)
        cindex = concordance_index_fast(results["hazard"], results["times"], results["events"])

        print(f"  Epoch {epoch}: Loss={epoch_loss['total']:.4f} (Cox={epoch_loss['cox']:.4f}, "
              f"Orth={epoch_loss['orth']:.4f}) | Val C-index={cindex:.4f}")

    # 7. Verify orthogonality is being penalized
    model.eval()
    with torch.no_grad():
        out = model(batch["dna"].to(device), batch["rna"].to(device), batch["protein"].to(device))
        embs = out["embeddings"]
        for i, name_i in enumerate(["DNA", "RNA", "Protein"]):
            for j, name_j in enumerate(["DNA", "RNA", "Protein"]):
                if j <= i:
                    continue
                zi = embs[i] - embs[i].mean(0, keepdim=True)
                zj = embs[j] - embs[j].mean(0, keepdim=True)
                cross = torch.mm(zi.T, zj)
                frob = torch.sqrt(torch.sum(cross ** 2)).item() / batch["dna"].shape[0]
                print(f"  Cross-corr Frobenius norm ({name_i} x {name_j}): {frob:.4f}")

    print("\n" + "=" * 60)
    print("SMOKE TEST PASSED (OK)")
    print("=" * 60)

if __name__ == "__main__":
    smoke_test()
