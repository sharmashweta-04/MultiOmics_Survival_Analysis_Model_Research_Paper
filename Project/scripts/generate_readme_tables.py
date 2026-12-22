import os
import json
import numpy as np

def generate_markdown_table(raw_scores_path, reference_N=None, cohort_name=""):
    with open(raw_scores_path, "r") as f:
        data = json.load(f)

    model_keys = {
        "DHOF (Full)": ("dhof_scores", "dhof"),
        "No-Var Ablation": ("no_var_scores", "no_var"),
        "RSF": ("rsf_scores", "rsf"),
        "Naïve Concatenation": ("concat_scores", "concat"),
        "No-Orth Ablation": ("no_orth_scores", "no_orth"),
        "CoxNet": ("coxnet_scores", "coxnet"),
        "Attention Fusion": ("attn_scores", "attn"),
    }

    scores_dict = {name: data[skey] for name, (skey, _) in model_keys.items() if skey in data}
    key_map = {name: ckey for name, (_, ckey) in model_keys.items()}
    dhof_name = "DHOF (Full)"
    pairwise = data.get("pairwise_results", {})

    lines = []
    lines.append("| Model | Mean ± SD | 95% Percentile Interval | Δ vs DHOF | Cohen's *d* | *p*_adj |")
    lines.append("|:---|:---:|:---:|:---:|:---:|:---:|")

    other_models = sorted(
        [name for name in scores_dict if name != dhof_name],
        key=lambda name: np.mean(scores_dict[name]),
        reverse=True,
    )
    ordered_models = [dhof_name] + other_models

    for name in ordered_models:
        scores = np.array(scores_dict[name])
        mean_score = np.mean(scores)
        std_score = np.std(scores, ddof=1)
        ci_key = key_map[name]
        ci_lower, ci_upper = np.percentile(scores, [2.5, 97.5])

        if name == dhof_name:
            lines.append(f"| **DHOF (Full)** | **{mean_score:.4f} ± {std_score:.4f}** | [{ci_lower:.3f}, {ci_upper:.3f}] | — | — | — |")
        else:
            diff = mean_score - np.mean(scores_dict[dhof_name])
            diff_str = f"+{diff:.4f}" if diff >= 0 else f"{diff:.4f}"
            res = pairwise[f"dhof_vs_{ci_key}"]
            cohens_d = res["cohens_d"]
            adj_p = res["adj_p_val"]
            bold = "**" if name == "No-Var Ablation" else ""
            lines.append(f"| {bold}{name}{bold} | {mean_score:.4f} ± {std_score:.4f} | [{ci_lower:.3f}, {ci_upper:.3f}] | {diff_str} | {cohens_d:.2f} | {adj_p:.3f} |")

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
