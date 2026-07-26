import os
import json
import numpy as np
from scipy.stats import t as t_dist

def nadeau_bengio_corrected_ttest(x_scores, y_scores, n_train, n_test, n_runs=25):
    diffs = np.array(x_scores) - np.array(y_scores)
    mean_diff = np.mean(diffs)
    variance = np.var(diffs, ddof=1)
    
    # Correction factor
    c_factor = (1.0 / n_runs) + (float(n_test) / float(n_train))
    se_c = np.sqrt(c_factor * variance)
    
    t_c = mean_diff / (se_c + 1e-8)
    p_val = 2.0 * (1.0 - t_dist.cdf(abs(t_c), df=n_runs - 1))
    
    cohens_d = mean_diff / (np.std(diffs, ddof=1) + 1e-8)
    
    return {
        "mean_diff": float(mean_diff),
        "std_diff": float(np.std(diffs, ddof=1)),
        "p_val": float(p_val),
        "cohens_d": float(cohens_d)
    }

def holm_bonferroni_correction(p_values):
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    adjusted_p = np.zeros(n)
    
    prev_adj = 0.0
    for idx, orig_idx in enumerate(sorted_indices):
        p_val = p_values[orig_idx]
        adj = p_val * (n - idx)
        adj = min(max(adj, prev_adj), 1.0)
        adjusted_p[orig_idx] = adj
        prev_adj = adj
        
    return adjusted_p.tolist()

def generate_markdown_table(raw_scores_path, reference_N, cohort_name):
    with open(raw_scores_path, "r") as f:
        data = json.load(f)
        
    # Map raw_scores keys to pretty names
    # BRCA keys: dhof_scores, concat_scores, attn_scores, no_orth_scores, no_var_scores, coxnet_scores, rsf_scores
    model_keys = {
        "DHOF (Full)": "dhof_scores",
        "No-Var Ablation": "no_var_scores",
        "RSF": "rsf_scores",
        "Naïve Concatenation": "concat_scores",
        "No-Orth Ablation": "no_orth_scores",
        "CoxNet": "coxnet_scores",
        "Attention Fusion": "attn_scores"
    }
    
    # Calculate stats
    n_train = int(0.64 * reference_N)
    n_test = int(0.20 * reference_N)
    
    # Collect scores
    scores_dict = {}
    for name, key in model_keys.items():
        if key in data:
            scores_dict[name] = data[key]
            
    # Pairwise comparisons against DHOF
    dhof_name = "DHOF (Full)"
    
    # Run pairwise tests for Holm-Bonferroni correction
    p_values = []
    comparisons = []
    for name in scores_dict:
        if name == dhof_name:
            continue
        res = nadeau_bengio_corrected_ttest(
            scores_dict[dhof_name], scores_dict[name],
            n_train=n_train, n_test=n_test
        )
        p_values.append(res["p_val"])
        comparisons.append((name, res))
        
    adjusted_p = holm_bonferroni_correction(p_values)
    
    adj_p_dict = {}
    for idx, (name, res) in enumerate(comparisons):
        res["adj_p_val"] = adjusted_p[idx]
        adj_p_dict[name] = res

    # Build markdown
    lines = []
    lines.append("| Model | Mean ± SD | 95 % Bootstrap CI | Δ vs DHOF | Cohen's *d* | *p*_adj |")
    lines.append("|:---|:---:|:---:|:---:|:---:|:---:|")
    
    # We output models in order: DHOF first, then others sorted by mean score descending
    other_models = [name for name in scores_dict if name != dhof_name]
    other_models = sorted(other_models, key=lambda name: np.mean(scores_dict[name]), reverse=True)
    
    ordered_models = [dhof_name] + other_models
    
    for name in ordered_models:
        scores = np.array(scores_dict[name])
        mean_score = np.mean(scores)
        std_score = np.std(scores, ddof=1)
        
        # Bootstrap CI
        # If bootstrap_cis key is present, read it, otherwise fallback
        ci_lower, ci_upper = 0.5, 0.5
        ci_key = "dhof" if name == "DHOF (Full)" else \
                 "no_var" if name == "No-Var Ablation" else \
                 "rsf" if name == "RSF" else \
                 "concat" if name == "Naïve Concatenation" else \
                 "no_orth" if name == "No-Orth Ablation" else \
                 "coxnet" if name == "CoxNet" else \
                 "attn"
        if "bootstrap_cis" in data and ci_key in data["bootstrap_cis"]:
            ci_lower, ci_upper = data["bootstrap_cis"][ci_key]
        else:
            # Recompute bootstrap CI on the 25 fold scores (simpler fallback, but we should try to match train.py logic)
            # train.py uses pooled patient predictions, but if not available we bootstrap the fold means
            np.random.seed(42)
            boot_means = []
            for _ in range(1000):
                boot_means.append(np.mean(np.random.choice(scores, size=len(scores), replace=True)))
            ci_lower = np.percentile(boot_means, 2.5)
            ci_upper = np.percentile(boot_means, 97.5)
            
        if name == dhof_name:
            lines.append(f"| **DHOF (Full)** | **{mean_score:.4f} ± {std_score:.4f}** | [{ci_lower:.3f}, {ci_upper:.3f}] | — | — | — |")
        else:
            diff = mean_score - np.mean(scores_dict[dhof_name])
            diff_str = f"+{diff:.4f}" if diff >= 0 else f"{diff:.4f}"
            res = adj_p_dict[name]
            cohens_d = res["cohens_d"]
            adj_p = res["adj_p_val"]
            
            bold_prefix = "**" if name in ["No-Var Ablation"] else ""
            bold_suffix = "**" if name in ["No-Var Ablation"] else ""
            
            lines.append(f"| {bold_prefix}{name}{bold_suffix} | {mean_score:.4f} ± {std_score:.4f} | [{ci_lower:.3f}, {ci_upper:.3f}] | {diff_str} | {cohens_d:.2f} | {adj_p:.3f} |")
            
    return "\n".join(lines)

def update_readme():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    readme_path = os.path.join(project_root, "README.md")
    
    brca_json = os.path.join(project_root, "results", "raw_scores.json")
    luad_json = os.path.join(project_root, "results_luad", "raw_scores.json")
    
    brca_table = generate_markdown_table(brca_json, reference_N=852, cohort_name="BRCA")
    luad_table = generate_markdown_table(luad_json, reference_N=507, cohort_name="LUAD")
    
    with open(readme_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    def replace_block(text, marker_start, marker_end, replacement):
        start_idx = text.find(marker_start)
        end_idx = text.find(marker_end)
        if start_idx == -1 or end_idx == -1:
            print(f"Warning: Markers {marker_start} not found.")
            return text
        return text[:start_idx + len(marker_start)] + "\n\n" + replacement + "\n\n" + text[end_idx:]

    content = replace_block(content, "<!-- AUTO-GENERATED-TABLE:BRCA:START -->", "<!-- AUTO-GENERATED-TABLE:BRCA:END -->", brca_table)
    content = replace_block(content, "<!-- AUTO-GENERATED-TABLE:LUAD:START -->", "<!-- AUTO-GENERATED-TABLE:LUAD:END -->", luad_table)
    
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(content)
    print("README.md tables successfully updated.")

if __name__ == "__main__":
    update_readme()
