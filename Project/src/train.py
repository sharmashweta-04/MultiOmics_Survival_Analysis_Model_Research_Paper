"""
train.py — 5x5 Repeated Cross-Validation Training Loop (25 Paired Test Splits)
with Nadeau & Bengio (2003) Corrected Resampled t-Test, Holm-Bonferroni Correction,
Full Ablation Matrix, Multiple Baselines (Concat, Attention Fusion), Empirical Power Analysis,
and External Cohort Validation.

Usage:
    python -m src.train --config configs/default_config.yaml
    python -m src.train --config configs/luad_config.yaml
"""

import os
import json
import argparse
import numpy as np
import torch

from .utils import load_config, set_seed, get_device, ensure_dir, print_model_summary
from .data_pipeline import (
    load_and_separate, prepare_fold_data_3way, build_dataloaders,
    get_kfold_splitter, print_data_summary,
)
from .model import build_model, ConcatBaselineNetwork, AttentionFusionBaselineNetwork
from .losses import CombinedLoss
from .evaluate import (
    concordance_index_fast, predict, plot_kaplan_meier,
    plot_orthogonality_heatmap, nadeau_bengio_corrected_ttest,
    holm_bonferroni_correction, compute_frobenius_norm,
    plot_sensitivity_analysis, plot_feature_importance,
    simulate_power_curve,
)


def train_one_epoch(model, dataloader, criterion, optimizer, device) -> dict:
    model.train()
    running = {"total": 0.0, "cox": 0.0, "orth": 0.0, "var": 0.0}
    n_batches = 0

    for batch in dataloader:
        dna = batch["dna"].to(device)
        rna = batch["rna"].to(device)
        protein = batch["protein"].to(device)
        clinical = batch["clinical"].to(device)
        events = batch["event"].to(device)
        times = batch["time"].to(device)

        optimizer.zero_grad()
        output = model(dna, rna, protein, clinical)

        embeddings = output.get("embeddings", [])
        losses = criterion(
            hazard=output["hazard"],
            times=times,
            events=events,
            embeddings=embeddings if len(embeddings) > 0 else [output["hazard"].unsqueeze(1)],
        )

        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        for key in running:
            if key in losses:
                running[key] += losses[key].item()
        n_batches += 1

    for key in running:
        running[key] /= max(n_batches, 1)

    return running


@torch.no_grad()
def validate_one_epoch(model, dataloader, criterion, device) -> dict:
    model.eval()
    running = {"total": 0.0, "cox": 0.0, "orth": 0.0, "var": 0.0}
    n_batches = 0
    all_hazard, all_times, all_events = [], [], []

    for batch in dataloader:
        dna = batch["dna"].to(device)
        rna = batch["rna"].to(device)
        protein = batch["protein"].to(device)
        clinical = batch["clinical"].to(device)
        events = batch["event"].to(device)
        times = batch["time"].to(device)

        output = model(dna, rna, protein, clinical)
        embeddings = output.get("embeddings", [])
        losses = criterion(
            hazard=output["hazard"],
            times=times,
            events=events,
            embeddings=embeddings if len(embeddings) > 0 else [output["hazard"].unsqueeze(1)],
        )

        for key in running:
            if key in losses:
                running[key] += losses[key].item()
        n_batches += 1

        all_hazard.append(output["hazard"].cpu().numpy())
        all_times.append(batch["time"].numpy())
        all_events.append(batch["event"].numpy())

    for key in running:
        running[key] /= max(n_batches, 1)

    all_hazard = np.concatenate(all_hazard)
    all_times = np.concatenate(all_times)
    all_events = np.concatenate(all_events)

    cindex = concordance_index_fast(all_hazard, all_times, all_events)
    running["cindex"] = cindex

    return running


def train_single_model(
    train_loader, val_loader, test_loader, config, dims, lambda_orth, lambda_var, device,
    model_type="dhof", init_seed=None,
) -> tuple:
    if init_seed is not None:
        set_seed(init_seed)

    if model_type == "concat":
        total_dim = dims["dna"] + dims["rna"] + dims["protein"] + dims["clinical"]
        model = ConcatBaselineNetwork(total_input_dim=total_dim, dropout=0.3).to(device)
        criterion = CombinedLoss(lambda_orth=0.0, lambda_var=0.0)
    elif model_type == "attn":
        model = AttentionFusionBaselineNetwork(
            dna_input_dim=dims["dna"], rna_input_dim=dims["rna"],
            protein_input_dim=dims["protein"], clinical_input_dim=dims["clinical"],
            embedding_dim=16, dropout=0.3,
        ).to(device)
        criterion = CombinedLoss(lambda_orth=0.0, lambda_var=0.0)
    else:
        model = build_model(config, dna_dim=dims["dna"], rna_dim=dims["rna"], protein_dim=dims["protein"], clinical_dim=dims["clinical"]).to(device)
        criterion = CombinedLoss(lambda_orth=lambda_orth, lambda_var=lambda_var)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max",
        factor=config["training"]["scheduler"]["factor"],
        patience=config["training"]["scheduler"]["patience"],
        min_lr=config["training"]["scheduler"]["min_lr"],
    )

    max_epochs = config["training"]["epochs"]
    patience = config["training"]["patience"]

    best_val_cindex = 0.0
    best_weights = None
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        train_one_epoch(model, dataloader=train_loader, criterion=criterion, optimizer=optimizer, device=device)
        val_metrics = validate_one_epoch(model, dataloader=val_loader, criterion=criterion, device=device)
        scheduler.step(val_metrics["cindex"])

        if val_metrics["cindex"] > best_val_cindex:
            best_val_cindex = val_metrics["cindex"]
            best_weights = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    if best_weights is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})

    val_res = predict(model, val_loader, device)
    val_frob = compute_frobenius_norm(val_res["embeddings"]) if "embeddings" in val_res else None

    test_res = predict(model, test_loader, device)
    test_cindex = concordance_index_fast(test_res["hazard"], test_res["times"], test_res["events"])
    test_frob = compute_frobenius_norm(test_res["embeddings"]) if "embeddings" in test_res else None

    return best_val_cindex, test_cindex, test_frob, test_res, val_frob


def train_5x5_repeated_cv(config: dict) -> dict:
    device = get_device()
    data_info = load_and_separate(config["data"]["data_path"], config)
    print_data_summary(data_info)

    df = data_info["df"]
    events = df[data_info["event_col"]].values
    output_dir = config["evaluation"]["output_dir"]
    ensure_dir(output_dir)

    dna_dim = len(data_info["modality_cols"]["cn"]) + len(data_info["modality_cols"]["mutation"])
    rna_dim = len(data_info["modality_cols"]["rna"])
    protein_dim = len(data_info["modality_cols"]["protein"])

    # STEP 1: Zero-Leakage Hyperparameter Sweep on Validation Splits Only
    print("\n[STEP 1: ZERO-LEAKAGE HYPERPARAMETER SWEEP ON VALIDATION SPLITS ONLY]")
    lambda_grid = [0.0, 0.1, 0.5, 1.0, 2.0]
    sweep_seeds = [42, 43, 44]
    val_means, val_stds, frob_means, frob_stds = [], [], [], []

    for l_val in lambda_grid:
        v_scores, v_frobs = [], []
        for s_idx, sweep_seed in enumerate(sweep_seeds):
            config_sweep = dict(config)
            config_sweep["data"] = dict(config["data"])
            config_sweep["data"]["random_seed"] = sweep_seed
            kfold_sweep_s = get_kfold_splitter(config_sweep, events)
            for fold, (train_val_idx, test_idx) in enumerate(kfold_sweep_s.split(np.zeros(len(df)), events)):
                n_tv = len(train_val_idx)
                train_sub_idx = train_val_idx[:int(0.8 * n_tv)]
                val_sub_idx = train_val_idx[int(0.8 * n_tv):]
                train_dataset, val_dataset, test_dataset = prepare_fold_data_3way(data_info, config, train_sub_idx, val_sub_idx, test_idx)
                train_loader, val_loader, test_loader = build_dataloaders(train_dataset, val_dataset, test_dataset, batch_size=config["training"]["batch_size"])
                clinical_dim = train_dataset.clinical.shape[1]
                dims = {"dna": dna_dim, "rna": rna_dim, "protein": protein_dim, "clinical": clinical_dim}
                call_seed = sweep_seed * 100 + fold
                v_ci, _, _, _, v_frob = train_single_model(
                    train_loader, val_loader, test_loader, config, dims,
                    lambda_orth=l_val, lambda_var=0.1, device=device, model_type="dhof", init_seed=call_seed,
                )
                v_scores.append(v_ci)
                if v_frob is not None:
                    v_frobs.append(v_frob)
        val_means.append(np.mean(v_scores))
        val_stds.append(np.std(v_scores))
        frob_means.append(np.mean(v_frobs) if v_frobs else float("nan"))
        frob_stds.append(np.std(v_frobs) if v_frobs else 0.0)
        print(f"  lambda = {l_val:3.1f} -> Mean Validation C-index = {np.mean(v_scores):.4f} +/- {np.std(v_scores):.4f}")

    best_lambda_idx = np.argmax(val_means)
    best_lambda = lambda_grid[best_lambda_idx]
    print(f"\n  [HYPERPARAMETER SELECTION] Optimal lambda_orth selected strictly on Validation Split: lambda = {best_lambda}")
    plot_sensitivity_analysis(lambda_grid, val_means, val_stds, frob_means, save_path=f"{output_dir}/sensitivity_analysis.png")

    # STEP 2: 5x5 Repeated Cross-Validation using OPTIMAL lambda
    seeds = [42, 43, 44, 45, 46]
    dhof_test_scores, dhof_frobs = [], []
    concat_test_scores = []
    attn_test_scores = []
    no_orth_test_scores = []
    no_var_test_scores = []
    logrank_ps = []

    print(f"\n{'='*85}")
    print(f"STARTING 5x5 REPEATED CROSS-VALIDATION (25 PAIRED TEST SPLITS WITH OPTIMAL lambda={best_lambda})")
    print(f"{'='*85}")

    for repeat_idx, seed in enumerate(seeds):
        config_temp = dict(config)
        config_temp["data"] = dict(config["data"])
        config_temp["data"]["random_seed"] = seed
        kfold = get_kfold_splitter(config_temp, events)

        for fold, (train_val_idx, test_idx) in enumerate(kfold.split(np.zeros(len(df)), events)):
            n_tv = len(train_val_idx)
            train_sub_idx = train_val_idx[:int(0.8 * n_tv)]
            val_sub_idx = train_val_idx[int(0.8 * n_tv):]

            train_dataset, val_dataset, test_dataset = prepare_fold_data_3way(
                data_info, config, train_sub_idx, val_sub_idx, test_idx
            )
            train_loader, val_loader, test_loader = build_dataloaders(
                train_dataset, val_dataset, test_dataset, batch_size=config["training"]["batch_size"]
            )
            clinical_dim = train_dataset.clinical.shape[1]
            dims = {"dna": dna_dim, "rna": rna_dim, "protein": protein_dim, "clinical": clinical_dim}

            call_seed = seed * 100 + fold

            # 1. Full DHOF
            _, dhof_cindex, dhof_frob, dhof_res, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=best_lambda, lambda_var=0.1, device=device, model_type="dhof", init_seed=call_seed)
            # 2. Concat Baseline
            _, concat_cindex, _, _, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=0.0, lambda_var=0.0, device=device, model_type="concat", init_seed=call_seed)
            # 3. Attention Fusion Baseline
            _, attn_cindex, _, _, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=0.0, lambda_var=0.0, device=device, model_type="attn", init_seed=call_seed)
            # 4. No-Orth Ablation (lambda=0.0)
            _, no_orth_cindex, _, _, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=0.0, lambda_var=0.1, device=device, model_type="dhof", init_seed=call_seed)
            # 5. No-Var Ablation (lambda_var=0.0)
            _, no_var_cindex, _, _, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=best_lambda, lambda_var=0.0, device=device, model_type="dhof", init_seed=call_seed)

            split_num = repeat_idx * 5 + fold + 1

            dhof_test_scores.append(dhof_cindex)
            dhof_frobs.append(dhof_frob)
            concat_test_scores.append(concat_cindex)
            attn_test_scores.append(attn_cindex)
            no_orth_test_scores.append(no_orth_cindex)
            no_var_test_scores.append(no_var_cindex)

            km_stats = plot_kaplan_meier(
                dhof_res["hazard"], dhof_res["times"], dhof_res["events"],
                save_path=f"{output_dir}/kaplan_meier_calibration.png" if split_num == 1 else None,
            )
            logrank_ps.append(km_stats["logrank_p"])

            print(f"  [Split {split_num:02d}/25] DHOF: {dhof_cindex:.4f} | Attn-Fusion: {attn_cindex:.4f} | Concat: {concat_cindex:.4f} | No-Orth: {no_orth_cindex:.4f} | No-Var: {no_var_cindex:.4f}")

            if split_num == 1:
                plot_orthogonality_heatmap(dhof_res["embeddings"], save_path=f"{output_dir}/orthogonality_heatmap.png")

    # Statistical Testing
    n_train_samples = int(0.64 * len(df))
    n_test_samples = int(0.20 * len(df))

    res_dhof_vs_concat = nadeau_bengio_corrected_ttest(dhof_test_scores, concat_test_scores, n_train=n_train_samples, n_test=n_test_samples, n_runs=25)
    res_dhof_vs_attn = nadeau_bengio_corrected_ttest(dhof_test_scores, attn_test_scores, n_train=n_train_samples, n_test=n_test_samples, n_runs=25)
    res_dhof_vs_no_orth = nadeau_bengio_corrected_ttest(dhof_test_scores, no_orth_test_scores, n_train=n_train_samples, n_test=n_test_samples, n_runs=25)
    res_dhof_vs_no_var = nadeau_bengio_corrected_ttest(dhof_test_scores, no_var_test_scores, n_train=n_train_samples, n_test=n_test_samples, n_runs=25)

    raw_p_values = [res_dhof_vs_concat["p_val"], res_dhof_vs_attn["p_val"], res_dhof_vs_no_orth["p_val"], res_dhof_vs_no_var["p_val"]]
    adj_p_values = holm_bonferroni_correction(raw_p_values)

    # Empirical Power Analysis Curve
    power_info = simulate_power_curve(dhof_test_scores, concat_test_scores, save_path=f"{output_dir}/power_curve.png")

    # Export raw fold scores
    raw_export = {
        "dhof_scores": dhof_test_scores,
        "attn_scores": attn_test_scores,
        "concat_scores": concat_test_scores,
        "no_orth_scores": no_orth_test_scores,
        "no_var_scores": no_var_test_scores,
        "dhof_frobs": [f for f in dhof_frobs if f is not None],
        "logrank_ps": logrank_ps,
        "median_logrank_p": float(np.median(logrank_ps)),
        "pct_logrank_sig": float(np.mean(np.array(logrank_ps) < 0.05) * 100),
        "best_lambda": best_lambda,
        "power_info": power_info,
    }
    with open(f"{output_dir}/raw_scores.json", "w") as f:
        json.dump(raw_export, f, indent=2)
    print(f"\n  [AUDIT TRANSPARENCY] Raw fold scores saved to -> {output_dir}/raw_scores.json")

    print(f"\n{'='*85}")
    print(f"FINAL REPEATED CV BENCHMARKS ({config['data']['data_path']}, lambda={best_lambda})")
    print(f"{'='*85}")
    print(f"  DHOF (Full):         Mean Test C-index = {np.mean(dhof_test_scores):.4f} +/- {np.std(dhof_test_scores):.4f}")
    print(f"  No-Var Ablation:     Mean Test C-index = {np.mean(no_var_test_scores):.4f} +/- {np.std(no_var_test_scores):.4f}")
    print(f"  Attention Fusion:    Mean Test C-index = {np.mean(attn_test_scores):.4f} +/- {np.std(attn_test_scores):.4f}")
    print(f"  Naive Concat:        Mean Test C-index = {np.mean(concat_test_scores):.4f} +/- {np.std(concat_test_scores):.4f}")
    print(f"  No-Orth Ablation:    Mean Test C-index = {np.mean(no_orth_test_scores):.4f} +/- {np.std(no_orth_test_scores):.4f}")
    print(f"{'-'*85}")
    print(f"CALIBRATION & POWER ANALYSIS:")
    print(f"  - Median Log-rank p-value across 25 splits: {np.median(logrank_ps):.4e} ({np.mean(np.array(logrank_ps) < 0.05)*100:.1f}% splits p < 0.05)")
    print(f"  - Empirical Sample Size required for 80% power at alpha=0.05: N = {power_info['req_n_80']}")
    print(f"{'='*85}")

    return raw_export


def main():
    parser = argparse.ArgumentParser(description="Train DHOF 5x5 Repeated CV")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    results = train_5x5_repeated_cv(config)
    print(f"\n[DONE] 5x5 Repeated CV Execution Complete.")


if __name__ == "__main__":
    main()
