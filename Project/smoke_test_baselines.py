import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from src.utils import load_config, set_seed, get_device, print_model_summary
from src.data_pipeline import load_and_separate, prepare_fold_data_3way, build_dataloaders, print_data_summary
from src.model import build_model
from src.losses import CombinedLoss
from src.evaluate import predict, concordance_index_fast, bootstrap_cindex_ci, nadeau_bengio_corrected_ttest, holm_bonferroni_correction
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest
from src.train import get_flat_features_and_targets, train_single_model

def smoke_test_baselines():
    print("=" * 60)
    print("SMOKE TEST FOR CLASSICAL BASELINES AND BOOTSTRAP CIs")
    print("=" * 60)

    config = load_config("configs/default_config.yaml")
    # Quick configurations for fast execution
    config["training"]["epochs"] = 2
    config["training"]["batch_size"] = 64
    config["training"]["patience"] = 1

    set_seed(42)
    device = get_device()

    data_info = load_and_separate(config["data"]["data_path"], config)
    df = data_info["df"]
    n = len(df)
    indices = np.arange(n)
    np.random.shuffle(indices)

    # 1 fold split
    train_idx = indices[:int(0.6 * n)]
    val_idx = indices[int(0.6 * n):int(0.8 * n)]
    test_idx = indices[int(0.8 * n):]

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
    dims = {"dna": dna_dim, "rna": rna_dim, "protein": protein_dim, "clinical": clinical_dim}

    print("\n--- Training Deep Models ---")
    # DHOF
    _, dhof_ci, _, dhof_res, _, dhof_model = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=1.0, lambda_var=0.1, device=device, model_type="dhof", init_seed=42)
    # Concat
    _, concat_ci, _, concat_res, _, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=0.0, lambda_var=0.0, device=device, model_type="concat", init_seed=42)
    # Attention Fusion
    _, attn_ci, _, attn_res, _, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=0.0, lambda_var=0.0, device=device, model_type="attn", init_seed=42)
    # No-Orth
    _, no_orth_ci, _, no_orth_res, _, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=0.0, lambda_var=0.1, device=device, model_type="dhof", init_seed=42)
    # No-Var
    _, no_var_ci, _, no_var_res, _, _ = train_single_model(train_loader, val_loader, test_loader, config, dims, lambda_orth=1.0, lambda_var=0.0, device=device, model_type="dhof", init_seed=42)

    print("\n--- Training Classical Baselines ---")
    X_tr, y_tr = get_flat_features_and_targets(train_dataset)
    X_te, y_te = get_flat_features_and_targets(test_dataset)

    # Coxnet
    cox = CoxnetSurvivalAnalysis(alphas=[0.1], l1_ratio=0.5)
    cox.fit(X_tr, y_tr)
    cox_pred = cox.predict(X_te)
    cox_ci = concordance_index_fast(cox_pred, y_te['Time'], y_te['Status'])

    # RSF
    rsf = RandomSurvivalForest(n_estimators=10, max_depth=3, random_state=42, n_jobs=-1)
    rsf.fit(X_tr, y_tr)
    rsf_pred = rsf.predict(X_te)
    rsf_ci = concordance_index_fast(rsf_pred, y_te['Time'], y_te['Status'])

    print(f"C-indices: DHOF={dhof_ci:.4f}, Concat={concat_ci:.4f}, Attn={attn_ci:.4f}, No-Orth={no_orth_ci:.4f}, No-Var={no_var_ci:.4f}, Coxnet={cox_ci:.4f}, RSF={rsf_ci:.4f}")

    print("\n--- Testing Bootstrap CI ---")
    lower, upper = bootstrap_cindex_ci(y_te['Time'], y_te['Status'], cox_pred, n_bootstrap=100)
    print(f"Coxnet Bootstrap CI (100 bootstraps): [{lower:.4f}, {upper:.4f}]")

    print("\n--- Testing Pairwise Corrected t-Test ---")
    models = {
        "dhof": [dhof_ci] * 25,
        "concat": [concat_ci] * 25,
        "attn": [attn_ci] * 25,
        "no_orth": [no_orth_ci] * 25,
        "no_var": [no_var_ci] * 25,
        "coxnet": [cox_ci] * 25,
        "rsf": [rsf_ci] * 25,
    }
    keys = list(models.keys())
    pairwise_results = {}
    raw_p_values = []
    comparison_pairs = []

    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            res = nadeau_bengio_corrected_ttest(
                models[k1], models[k2],
                n_train=int(0.64 * n), n_test=int(0.2 * n), n_runs=25
            )
            pairwise_results[f"{k1}_vs_{k2}"] = res
            raw_p_values.append(res["p_val"])
            comparison_pairs.append((k1, k2))

    adj_p_values = holm_bonferroni_correction(raw_p_values)
    print("Holm-Bonferroni Adjusted p-values for all 21 pairs (first 5 pairs shown):")
    for idx in range(5):
        k1, k2 = comparison_pairs[idx]
        print(f"  {k1} vs {k2}: raw_p={raw_p_values[idx]:.4f}, adj_p={adj_p_values[idx]:.4f}")

    print("\n--- Testing generate_feature_importance_report ---")
    from src.evaluate import generate_feature_importance_report
    dna_names = (
        list(data_info["modality_cols"]["cn"])
        + list(data_info["modality_cols"]["mutation"])
    )
    fi_results = generate_feature_importance_report(
        model=dhof_model,
        dataloader=test_loader,
        feature_names_dict={
            "dna":     dna_names,
            "rna":     list(data_info["modality_cols"]["rna"]),
            "protein": list(data_info["modality_cols"]["protein"]),
        },
        output_dir="results_smoke_test",
        top_k=5,
        device=device,
    )
    print(f"  DNA top feature: {fi_results['dna'].iloc[0]['feature_name']} (grad={fi_results['dna'].iloc[0]['mean_abs_gradient']:.6f})")
    print(f"  RNA top feature: {fi_results['rna'].iloc[0]['feature_name']} (grad={fi_results['rna'].iloc[0]['mean_abs_gradient']:.6f})")
    print(f"  Protein top feature: {fi_results['protein'].iloc[0]['feature_name']} (grad={fi_results['protein'].iloc[0]['mean_abs_gradient']:.6f})")

    print("\nSMOKE TEST PASSED [OK]")

if __name__ == "__main__":
    smoke_test_baselines()
