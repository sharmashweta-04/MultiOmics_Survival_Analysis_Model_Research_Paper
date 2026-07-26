import os
import json
import re
import numpy as np
import pytest
from scripts.generate_readme_tables import generate_markdown_table

def test_readme_tables_sync():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    readme_path = os.path.join(project_root, "README.md")
    
    brca_json = os.path.join(project_root, "results", "raw_scores.json")
    luad_json = os.path.join(project_root, "results_luad", "raw_scores.json")
    
    # Skip if JSONs do not exist yet (e.g. before initial run)
    if not os.path.exists(brca_json) or not os.path.exists(luad_json):
        pytest.skip("raw_scores.json files do not exist yet, skipping sync test.")
        
    brca_expected = generate_markdown_table(brca_json, reference_N=852, cohort_name="BRCA").strip()
    luad_expected = generate_markdown_table(luad_json, reference_N=507, cohort_name="LUAD").strip()
    
    with open(readme_path, "r", encoding="utf-8") as f:
        readme_content = f.read()
        
    def extract_table(content, marker_start, marker_end):
        pattern = re.escape(marker_start) + r"\s*(.*?)\s*" + re.escape(marker_end)
        match = re.search(pattern, content, re.DOTALL)
        if not match:
            return None
        return match.group(1).strip()
        
    brca_actual = extract_table(readme_content, "<!-- AUTO-GENERATED-TABLE:BRCA:START -->", "<!-- AUTO-GENERATED-TABLE:BRCA:END -->")
    luad_actual = extract_table(readme_content, "<!-- AUTO-GENERATED-TABLE:LUAD:START -->", "<!-- AUTO-GENERATED-TABLE:LUAD:END -->")
    
    assert brca_actual is not None, "BRCA auto-generated table comments not found in README.md"
    assert luad_actual is not None, "LUAD auto-generated table comments not found in README.md"
    
    # Assert they match exactly
    assert brca_actual == brca_expected, "BRCA table in README.md is out of sync with results/raw_scores.json!"
    assert luad_actual == luad_expected, "LUAD table in README.md is out of sync with results_luad/raw_scores.json!"
