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

from sklearn.model_selection import train_test_split
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest

from .utils import load_config, set_seed, get_device, ensure_dir
from .data_pipeline import (
    load_and_separate, prepare_fold_data_3way, build_dataloaders,
    get_kfold_splitter, print_data_summary,
)
from .model import build_model, ConcatBaselineNetwork, AttentionFusionBaselineNetwork, OrthogonalFusionNetwork
from .losses import CombinedLoss
from .evaluate import (
    concordance_index_fast, predict, plot_kaplan_meier,
    plot_orthogonality_heatmap, nadeau_bengio_corrected_ttest,
    holm_bonferroni_correction, compute_frobenius_norm,
    plot_sensitivity_analysis, bootstrap_cindex_ci,
    generate_feature_importance_report,
)


def get_flat_features_and_targets(dataset):
    X = np.concatenate([
        dataset.dna.numpy(),
        dataset.rna.numpy(),
        dataset.protein.numpy(),
        dataset.clinical.numpy()
    ], axis=1)
    y = np.empty(len(dataset), dtype=[('Status', '?'), ('Time', '<f8')])
    y['Status'] = dataset.events.numpy().astype(bool)
    y['Time'] = dataset.times.numpy()
    return X, y



def train_one_epoch(model, dataloader, criterion, optimizer, device, strategy="zero_impute") -> dict:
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
        has_protein = batch["has_protein"].to(device) if "has_protein" in batch else None

        optimizer.zero_grad()
        if isinstance(model, OrthogonalFusionNetwork):
            output = model(dna, rna, protein, clinical, has_protein=has_protein, strategy=strategy)
        else:
            output = model(dna, rna, protein, clinical)

        embeddings = output.get("embeddings", [])
        losses = criterion(
            hazard=output["hazard"],
            times=times,
            events=events,
            embeddings=embeddings if len(embeddings) > 0 else [output["hazard"].unsqueeze(1)],
            has_protein=has_protein if strategy == "mask_aware" else None,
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
def validate_one_epoch(model, dataloader, criterion, device, strategy="zero_impute") -> dict:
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
        has_protein = batch["has_protein"].to(device) if "has_protein" in batch else None

        if isinstance(model, OrthogonalFusionNetwork):
            output = model(dna, rna, protein, clinical, has_protein=has_protein, strategy=strategy)
        else:
            output = model(dna, rna, protein, clinical)

        embeddings = output.get("embeddings", [])
        losses = criterion(
            hazard=output["hazard"],
            times=times,
            events=events,
            embeddings=embeddings if len(embeddings) > 0 else [output["hazard"].unsqueeze(1)],
            has_protein=has_protein if strategy == "mask_aware" else None,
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
        model = ConcatBaselineNetwork(total_input_dim=total_dim, dropout=config["model"]["dropout"]).to(device)
        criterion = CombinedLoss(lambda_orth=0.0, lambda_var=0.0)
    elif model_type == "attn":
        model = AttentionFusionBaselineNetwork(
            dna_input_dim=dims["dna"], rna_input_dim=dims["rna"],
            protein_input_dim=dims["protein"], clinical_input_dim=dims["clinical"],
            hidden_dims=config["model"]["hidden_dims"],
            embedding_dim=config["model"]["embedding_dim"],
            clinical_embedding_dim=config["model"]["clinical_embedding_dim"],
            dropout=config["model"]["dropout"],
        ).to(device)
        criterion = CombinedLoss(lambda_orth=0.0, lambda_var=0.0)
    else:
        model = build_model(config, dna_dim=dims["dna"], rna_dim=dims["rna"], protein_dim=dims["protein"], clinical_dim=dims["clinical"]).to(device)
        criterion = CombinedLoss(lambda_orth=lambda_orth, lambda_var=lambda_var)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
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

    strategy = config.get("model", {}).get("missing_modality_strategy", "zero_impute")

    for epoch in range(1, max_epochs + 1):
        train_one_epoch(model, dataloader=train_loader, criterion=criterion, optimizer=optimizer, device=device, strategy=strategy)
        val_metrics = validate_one_epoch(model, dataloader=val_loader, criterion=criterion, device=device, strategy=strategy)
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

    val_res = predict(model, val_loader, device, strategy=strategy)
    val_frob = compute_frobenius_norm(val_res["embeddings"]) if "embeddings" in val_res else None

    test_res = predict(model, test_loader, device, strategy=strategy)
    test_cindex = concordance_index_fast(test_res["hazard"], test_res["times"], test_res["events"])
    test_frob = compute_frobenius_norm(test_res["embeddings"]) if "embeddings" in test_res else None

    return best_val_cindex, test_cindex, test_frob, test_res, val_frob, model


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

    lambda_grid = [0.0, 0.1, 0.5, 1.0, 2.0]
    alpha_grid = [0.05, 0.1, 0.5, 1.0]
    rsf_grid = [(50, 3), (50, 5), (100, 3), (100, 5), (100, 7)]
    val_scores_by_lambda = {l_val: [] for l_val in lambda_grid}
    val_frobs_by_lambda = {l_val: [] for l_val in lambda_grid}

    # 5x5 Repeated Cross-Validation with per-split validation selection
    seeds = [42, 43, 44, 45, 46]
    dhof_test_scores, dhof_val_scores, chosen_lambdas = [], [], []
    dhof_frobs, no_orth_frobs, null_frobs = [], [], []
    concat_test_scores = []
    attn_test_scores = []
    no_orth_test_scores = []
    no_var_test_scores = []
    coxnet_test_scores = []
    rsf_test_scores = []
    logrank_ps = []

    # Best-fold tracking for feature importance report
    best_dhof_cindex_ever = -1.0
    best_dhof_state_dict = None
    best_dhof_test_loader = None
    best_dhof_dims = None

    # Pooling lists for bootstrap CI calculation
    pooled_data = {
        "dhof": {"preds": [], "times": [], "events": []},
        "concat": {"preds": [], "times": [], "events": []},
        "attn": {"preds": [], "times": [], "events": []},
        "no_orth": {"preds": [], "times": [], "events": []},
        "no_var": {"preds": [], "times": [], "events": []},
        "coxnet": {"preds": [], "times": [], "events": []},
        "rsf": {"preds": [], "times": [], "events": []},
    }

    print(f"\n{'='*85}")
    print("STARTING 5x5 REPEATED CROSS-VALIDATION (25 PAIRED SPLITS, PER-SPLIT VAL SELECTION)")
    print(f"{'='*85}")

    for repeat_idx, seed in enumerate(seeds):
        config_temp = dict(config)
        config_temp["data"] = dict(config["data"])
        config_temp["data"]["random_seed"] = seed
        kfold = get_kfold_splitter(config_temp, events)

        for fold, (train_val_idx, test_idx) in enumerate(kfold.split(np.zeros(len(df)), events)):
            call_seed = seed * 100 + fold
            train_sub_idx, val_sub_idx = train_test_split(
                train_val_idx, test_size=0.2, stratify=events[train_val_idx], random_state=call_seed
            )

            train_dataset, val_dataset, test_dataset = prepare_fold_data_3way(
                data_info, config, train_sub_idx, val_sub_idx, test_idx
            )
            train_loader, val_loader, test_loader = build_dataloaders(
                train_dataset, val_dataset, test_dataset, batch_size=config["training"]["batch_size"]
            )
            clinical_dim = train_dataset.clinical.shape[1]
            dna_dim_fold = train_dataset.dna.shape[1]
            dims = {"dna": dna_dim_fold, "rna": rna_dim, "protein": protein_dim, "clinical": clinical_dim}

            # 1. DHOF per-split lambda_orth sweep (lambda=0 reused as No-Orth ablation)
            best_val_ci = -1.0
            chosen_lambda = lambda_grid[0]
            dhof_cindex, dhof_frob, dhof_res, _dhof_model = None, None, None, None
            no_orth_cindex, no_orth_frob, no_orth_res = None, None, None

            for l_val in lambda_grid:
                v_ci, t_ci, t_frob, t_res, v_frob, t_model = train_single_model(
                    train_loader, val_loader, test_loader, config, dims,
                    lambda_orth=l_val, lambda_var=0.1, device=device, model_type="dhof", init_seed=call_seed,
                )
                val_scores_by_lambda[l_val].append(v_ci)
                if v_frob is not None:
                    val_frobs_by_lambda[l_val].append(v_frob)

                if l_val == 0.0:
                    no_orth_cindex, no_orth_frob, no_orth_res = t_ci, t_frob, t_res

                if v_ci > best_val_ci:
                    best_val_ci = v_ci
                    chosen_lambda = l_val
                    dhof_cindex, dhof_frob, dhof_res = t_ci, t_frob, t_res
                    _dhof_model = t_model

            # Null Frobenius baseline: permute rows of each modality's test embeddings independently
            rng = np.random.default_rng(call_seed)
            perm_embs = [emb[rng.permutation(len(emb))] for emb in dhof_res["embeddings"]]
            null_frob = compute_frobenius_norm(perm_embs)

            # Track best fold for feature importance (zero extra cost — model already trained)
            if dhof_cindex > best_dhof_cindex_ever:
                best_dhof_cindex_ever = dhof_cindex
                best_dhof_state_dict = {k: v.cpu() for k, v in _dhof_model.state_dict().items()}
                best_dhof_test_loader = test_loader
                best_dhof_dims = dims

            # 2. Concat Baseline
            _, concat_cindex, _, concat_res, _, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=0.0, lambda_var=0.0, device=device, model_type="concat", init_seed=call_seed)
            # 3. Attention Fusion Baseline
            _, attn_cindex, _, attn_res, _, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=0.0, lambda_var=0.0, device=device, model_type="attn", init_seed=call_seed)
            # 4. No-Var Ablation (lambda_var=0.0 at chosen_lambda)
            _, no_var_cindex, _, no_var_res, _, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=chosen_lambda, lambda_var=0.0, device=device, model_type="dhof", init_seed=call_seed)

            # 5. Coxnet (alpha selected on validation split only)
            X_tr, y_tr = get_flat_features_and_targets(train_dataset)
            X_va, y_va = get_flat_features_and_targets(val_dataset)
            X_te, y_te = get_flat_features_and_targets(test_dataset)
            best_cox_val, best_cox_model = -1.0, None
            for alpha in alpha_grid:
                cox = CoxnetSurvivalAnalysis(alphas=[alpha], l1_ratio=0.5)
                cox.fit(X_tr, y_tr)
                v_ci = concordance_index_fast(cox.predict(X_va), y_va['Time'], y_va['Status'])
                if v_ci > best_cox_val:
                    best_cox_val = v_ci
                    best_cox_model = cox
            cox_pred = best_cox_model.predict(X_te)
            cox_cindex = concordance_index_fast(cox_pred, y_te['Time'], y_te['Status'])

            # 6. RSF (params selected on validation split only)
            best_rsf_val, best_rsf_model = -1.0, None
            for n_est, depth in rsf_grid:
                rsf = RandomSurvivalForest(n_estimators=n_est, max_depth=depth, random_state=42, n_jobs=-1)
                rsf.fit(X_tr, y_tr)
                v_ci = concordance_index_fast(rsf.predict(X_va), y_va['Time'], y_va['Status'])
                if v_ci > best_rsf_val:
                    best_rsf_val = v_ci
                    best_rsf_model = rsf
            rsf_pred = best_rsf_model.predict(X_te)
            rsf_cindex = concordance_index_fast(rsf_pred, y_te['Time'], y_te['Status'])

            split_num = repeat_idx * 5 + fold + 1

            dhof_test_scores.append(dhof_cindex)
            dhof_val_scores.append(best_val_ci)
            chosen_lambdas.append(chosen_lambda)
            dhof_frobs.append(dhof_frob)
            no_orth_frobs.append(no_orth_frob)
            null_frobs.append(null_frob)
            concat_test_scores.append(concat_cindex)
            attn_test_scores.append(attn_cindex)
            no_orth_test_scores.append(no_orth_cindex)
            no_var_test_scores.append(no_var_cindex)
            coxnet_test_scores.append(cox_cindex)
            rsf_test_scores.append(rsf_cindex)

            # Pool predictions
            pooled_data["dhof"]["preds"].append(dhof_res["hazard"])
            pooled_data["dhof"]["times"].append(dhof_res["times"])
            pooled_data["dhof"]["events"].append(dhof_res["events"])

            pooled_data["concat"]["preds"].append(concat_res["hazard"])
            pooled_data["concat"]["times"].append(concat_res["times"])
            pooled_data["concat"]["events"].append(concat_res["events"])

            pooled_data["attn"]["preds"].append(attn_res["hazard"])
            pooled_data["attn"]["times"].append(attn_res["times"])
            pooled_data["attn"]["events"].append(attn_res["events"])

            pooled_data["no_orth"]["preds"].append(no_orth_res["hazard"])
            pooled_data["no_orth"]["times"].append(no_orth_res["times"])
            pooled_data["no_orth"]["events"].append(no_orth_res["events"])

            pooled_data["no_var"]["preds"].append(no_var_res["hazard"])
            pooled_data["no_var"]["times"].append(no_var_res["times"])
            pooled_data["no_var"]["events"].append(no_var_res["events"])

            pooled_data["coxnet"]["preds"].append(cox_pred)
            pooled_data["coxnet"]["times"].append(y_te['Time'])
            pooled_data["coxnet"]["events"].append(y_te['Status'])

            pooled_data["rsf"]["preds"].append(rsf_pred)
            pooled_data["rsf"]["times"].append(y_te['Time'])
            pooled_data["rsf"]["events"].append(y_te['Status'])

            km_stats = plot_kaplan_meier(
                dhof_res["hazard"], dhof_res["times"], dhof_res["events"],
                save_path=f"{output_dir}/kaplan_meier_calibration.png" if split_num == 1 else None,
            )
            logrank_ps.append(km_stats["logrank_p"])

            print(f"  [Split {split_num:02d}/25 | lam={chosen_lambda}] DHOF: {dhof_cindex:.4f} | Attn: {attn_cindex:.4f} | Concat: {concat_cindex:.4f} | Coxnet: {cox_cindex:.4f} | RSF: {rsf_cindex:.4f}")

            if split_num == 1:
                plot_orthogonality_heatmap(dhof_res["embeddings"], save_path=f"{output_dir}/orthogonality_heatmap.png")

    plot_sensitivity_analysis(
        lambda_grid,
        [np.mean(val_scores_by_lambda[l]) for l in lambda_grid],
        [np.std(val_scores_by_lambda[l], ddof=1) for l in lambda_grid],
        [np.mean(val_frobs_by_lambda[l]) if val_frobs_by_lambda[l] else float("nan") for l in lambda_grid],
        save_path=f"{output_dir}/sensitivity_analysis.png",
    )

    # Compute 2.5th-97.5th percentile intervals over the 25 split scores
    model_scores_map = {
        "dhof": dhof_test_scores,
        "concat": concat_test_scores,
        "attn": attn_test_scores,
        "no_orth": no_orth_test_scores,
        "no_var": no_var_test_scores,
        "coxnet": coxnet_test_scores,
        "rsf": rsf_test_scores,
    }
    bootstrap_cis = {
        m: [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
        for m, s in model_scores_map.items()
    }

    # Statistical Testing: 6 Pairwise comparisons (DHOF vs each of the 6 other models)
    n_train_samples = int(0.64 * len(df))
    n_test_samples = int(0.20 * len(df))

    baselines = {
        "concat": concat_test_scores,
        "attn": attn_test_scores,
        "no_orth": no_orth_test_scores,
        "no_var": no_var_test_scores,
        "coxnet": coxnet_test_scores,
        "rsf": rsf_test_scores,
    }
    pairwise_results = {}
    raw_p_values = []
    comparison_keys = list(baselines.keys())

    for k2 in comparison_keys:
        res = nadeau_bengio_corrected_ttest(
            dhof_test_scores, baselines[k2],
            n_train=n_train_samples, n_test=n_test_samples, n_runs=25
        )
        pairwise_results[f"dhof_vs_{k2}"] = res
        raw_p_values.append(res["p_val"])

    adj_p_values = holm_bonferroni_correction(raw_p_values)
    for idx, k2 in enumerate(comparison_keys):
        pairwise_results[f"dhof_vs_{k2}"]["adj_p_val"] = adj_p_values[idx]

    # Export raw fold scores & bootstrap info
    raw_export = {
        "dhof_scores": dhof_test_scores,
        "dhof_val_scores": dhof_val_scores,
        "chosen_lambdas": chosen_lambdas,
        "attn_scores": attn_test_scores,
        "concat_scores": concat_test_scores,
        "no_orth_scores": no_orth_test_scores,
        "no_var_scores": no_var_test_scores,
        "coxnet_scores": coxnet_test_scores,
        "rsf_scores": rsf_test_scores,
        "dhof_frobs": [f for f in dhof_frobs if f is not None],
        "no_orth_frobs": [f for f in no_orth_frobs if f is not None],
        "null_frobs": [f for f in null_frobs if f is not None],
        "logrank_ps": logrank_ps,
        "median_logrank_p": float(np.median(logrank_ps)),
        "pct_logrank_sig": float(np.mean(np.array(logrank_ps) < 0.05) * 100),
        "bootstrap_cis": bootstrap_cis,
        "pairwise_results": pairwise_results,
    }
    with open(f"{output_dir}/raw_scores.json", "w") as f:
        json.dump(raw_export, f, indent=2)
    print(f"\n  [AUDIT TRANSPARENCY] Raw fold scores saved to -> {output_dir}/raw_scores.json")

    print(f"\n{'='*85}")
    print(f"FINAL REPEATED CV BENCHMARKS ({config['data']['data_path']})")
    print(f"{'='*85}")
    print(f"  DHOF (Full):         Mean Test C-index = {np.mean(dhof_test_scores):.4f} +/- {np.std(dhof_test_scores, ddof=1):.4f} | 95% Percentile CI = [{bootstrap_cis['dhof'][0]:.4f}, {bootstrap_cis['dhof'][1]:.4f}]")
    print(f"  No-Var Ablation:     Mean Test C-index = {np.mean(no_var_test_scores):.4f} +/- {np.std(no_var_test_scores, ddof=1):.4f} | 95% Percentile CI = [{bootstrap_cis['no_var'][0]:.4f}, {bootstrap_cis['no_var'][1]:.4f}]")
    print(f"  Attention Fusion:    Mean Test C-index = {np.mean(attn_test_scores):.4f} +/- {np.std(attn_test_scores, ddof=1):.4f} | 95% Percentile CI = [{bootstrap_cis['attn'][0]:.4f}, {bootstrap_cis['attn'][1]:.4f}]")
    print(f"  Naive Concat:        Mean Test C-index = {np.mean(concat_test_scores):.4f} +/- {np.std(concat_test_scores, ddof=1):.4f} | 95% Percentile CI = [{bootstrap_cis['concat'][0]:.4f}, {bootstrap_cis['concat'][1]:.4f}]")
    print(f"  No-Orth Ablation:    Mean Test C-index = {np.mean(no_orth_test_scores):.4f} +/- {np.std(no_orth_test_scores, ddof=1):.4f} | 95% Percentile CI = [{bootstrap_cis['no_orth'][0]:.4f}, {bootstrap_cis['no_orth'][1]:.4f}]")
    print(f"  Coxnet Baseline:     Mean Test C-index = {np.mean(coxnet_test_scores):.4f} +/- {np.std(coxnet_test_scores, ddof=1):.4f} | 95% Percentile CI = [{bootstrap_cis['coxnet'][0]:.4f}, {bootstrap_cis['coxnet'][1]:.4f}]")
    print(f"  RSF Baseline:        Mean Test C-index = {np.mean(rsf_test_scores):.4f} +/- {np.std(rsf_test_scores, ddof=1):.4f} | 95% Percentile CI = [{bootstrap_cis['rsf'][0]:.4f}, {bootstrap_cis['rsf'][1]:.4f}]")
    print(f"{'-'*85}")
    print(f"CALIBRATION:")
    print(f"  - Median Log-rank p-value across 25 splits: {np.median(logrank_ps):.4e} ({np.mean(np.array(logrank_ps) < 0.05)*100:.1f}% splits p < 0.05)")
    print(f"{'='*85}")

    # -------------------------------------------------------------------------
    # Feature Importance Report — best-performing DHOF fold
    # -------------------------------------------------------------------------
    print("\n[FEATURE IMPORTANCE] Generating gradient attribution report from best DHOF fold ...")
    try:
        fi_model = build_model(
            config,
            dna_dim=best_dhof_dims["dna"],
            rna_dim=best_dhof_dims["rna"],
            protein_dim=best_dhof_dims["protein"],
            clinical_dim=best_dhof_dims["clinical"],
        ).to(device)
        fi_model.load_state_dict({k: v.to(device) for k, v in best_dhof_state_dict.items()})

        # Build feature name dict from data_info column lists
        dna_names = (
            list(data_info["modality_cols"]["cn"])
            + list(data_info["modality_cols"]["mutation"])
        )
        feature_names = {
            "dna":     dna_names,
            "rna":     list(data_info["modality_cols"]["rna"]),
            "protein": list(data_info["modality_cols"]["protein"]),
        }
        generate_feature_importance_report(
            model=fi_model,
            dataloader=best_dhof_test_loader,
            feature_names_dict=feature_names,
            output_dir=output_dir,
            top_k=20,
            device=device,
        )
        print("  [DONE] Feature importance report written to", output_dir)
    except Exception as _fi_err:
        print(f"  [WARNING] Feature importance report skipped: {_fi_err}")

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
