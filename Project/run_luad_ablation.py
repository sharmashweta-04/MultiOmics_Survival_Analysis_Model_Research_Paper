import os
import sys
import json
import numpy as np
import torch

from src.utils import load_config, set_seed, get_device
from src.data_pipeline import load_and_separate, prepare_fold_data_3way, build_dataloaders, get_kfold_splitter
from src.train import train_single_model

def run_ablation():
    print("=" * 70)
    print("LUAD MISSING MODALITY ABLATION STUDY")
    print("=" * 70)
    
    device = get_device()
    config = load_config("configs/luad_config.yaml")
    
    # Load best lambda from previous runs if available
    try:
        with open("results_luad/raw_scores.json", "r") as f:
            best_lambda = json.load(f).get("best_lambda", 0.5)
    except Exception:
        best_lambda = 0.5
    print(f"Using best lambda: {best_lambda}")
    
    data_info = load_and_separate(config["data"]["data_path"], config)
    df = data_info["df"]
    events = df[data_info["event_col"]].values
    
    dna_dim = len(data_info["modality_cols"]["cn"]) + len(data_info["modality_cols"]["mutation"])
    rna_dim = len(data_info["modality_cols"]["rna"])
    protein_dim = len(data_info["modality_cols"]["protein"])
    
    seeds = [42, 43, 44, 45, 46]
    
    results = {}
    
    for strategy in ["zero_impute", "mask_aware"]:
        print(f"\nEvaluating strategy: {strategy}")
        config["model"]["missing_modality_strategy"] = strategy
        scores = []
        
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
                dna_dim_fold = train_dataset.dna.shape[1]
                dims = {"dna": dna_dim_fold, "rna": rna_dim, "protein": protein_dim, "clinical": clinical_dim}
                
                call_seed = seed * 100 + fold
                
                _, test_ci, _, _, _, _ = train_single_model(
                    train_loader, val_loader, test_loader, config, dims,
                    lambda_orth=best_lambda, lambda_var=0.1, device=device,
                    model_type="dhof", init_seed=call_seed
                )
                scores.append(test_ci)
                print(f"  [{strategy}] Seed {seed} Fold {fold}: Test C-index = {test_ci:.4f}")
                
        results[strategy] = {
            "scores": scores,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores))
        }
        print(f"--> Strategy {strategy} Mean C-index: {results[strategy]['mean']:.4f} +/- {results[strategy]['std']:.4f}")
        
    # Append/Write results
    out_data = {"luad_ablation": results}
    
    # Save to both paths for safety
    for path in ["raw_scores_luad.json", "results_luad/raw_scores_luad.json"]:
        try:
            with open(path, "w") as f:
                json.dump(out_data, f, indent=2)
            print(f"Saved ablation results to: {path}")
        except Exception as e:
            print(f"Failed to save to {path}: {e}")

if __name__ == "__main__":
    run_ablation()
