import pytest
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.data_pipeline import load_and_separate, standardize_modalities, encode_clinical_split

def test_load_and_separate():
    # Construct a synthetic DataFrame
    data = {
        "time": [10, 20, 30],
        "vital.status": [1, 0, 1],
        "rs_rna1": [1.0, 2.0, 3.0],
        "cn_copy1": [0.5, -0.5, 0.0],
        "mu_mut1": [0, 1, 0],
        "pp_prot1": [1.2, 0.8, 1.5],
        "PR.Status": ["Pos", "Neg", "Pos"],
    }
    df = pd.DataFrame(data)
    
    config = {
        "data": {
            "modality_prefixes": {
                "rna": "rs_",
                "cn": "cn_",
                "mutation": "mu_",
                "protein": "pp_",
            },
            "clinical_columns": ["PR.Status"],
            "event_column": "vital.status",
            "time_column": "time",
        }
    }
    
    # To test this, we can write df to a temp csv or mock pd.read_csv.
    # Let's write to a temp file or mock it.
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        df.to_csv(tmp.name, index=False)
        tmp_name = tmp.name
        
    try:
        res = load_and_separate(tmp_name, config=config)
        assert "df" in res
        assert "modality_cols" in res
        mod_cols = res["modality_cols"]
        assert mod_cols["rna"] == ["rs_rna1"]
        assert mod_cols["cn"] == ["cn_copy1"]
        assert mod_cols["mutation"] == ["mu_mut1"]
        assert mod_cols["protein"] == ["pp_prot1"]
    finally:
        import os
        try:
            os.remove(tmp_name)
        except Exception:
            pass

def test_clinical_mode_imputation_leakage():
    # Check that mode imputation uses train_mode and does not leak val_mode
    data = {
        "PR.Status": ["Pos", "Pos", "Neg", np.nan, np.nan], # Mode of first 3 is "Pos"
    }
    df = pd.DataFrame(data)
    
    train_idx = np.array([0, 1, 2]) # 2 "Pos", 1 "Neg" -> Mode is "Pos"
    val_idx = np.array([3])
    test_idx = np.array([4])
    
    train_enc, val_enc, test_enc = encode_clinical_split(
        df,
        clinical_cols=["PR.Status"],
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx
    )
    
    # Let's reconstruct or verify that val/test were imputed with "Pos" (the train mode)
    # The mode for PR.Status in train is "Pos".
    # Therefore, val and test (which had NaNs) should be imputed with "Pos".
    # If they were imputed with "Pos", their encoded values should match the "Pos" encoding from train.
    assert train_enc.shape[1] == 2 # "Pos" and "Neg"
    
    # Train index 0 and 1 are "Pos", index 2 is "Neg".
    # Let's find which column corresponds to "Pos"
    pos_col_idx = np.argmax(train_enc[0])
    
    # Val and Test should have pos_col_idx active
    assert val_enc[0, pos_col_idx] == 1.0
    assert test_enc[0, pos_col_idx] == 1.0

def test_standardize_modalities_leakage():
    # Setup train, val, test dicts
    train_dict = {"rna": np.array([[1.0], [2.0], [3.0]], dtype=np.float32)}
    val_dict = {"rna": np.array([[10.0]], dtype=np.float32)} # If val set leaks, it would affect scaling
    test_dict = {"rna": np.array([[20.0]], dtype=np.float32)}
    
    # Copy them to avoid in-place corruption during comparison
    train_dict_copy = {k: v.copy() for k, v in train_dict.items()}
    val_dict_copy = {k: v.copy() for k, v in val_dict.items()}
    test_dict_copy = {k: v.copy() for k, v in test_dict.items()}
    
    tr_out, val_out, test_out, scalers = standardize_modalities(
        train_dict_copy, val_dict_copy, test_dict_copy, continuous_modalities=["rna"]
    )
    
    # Manually fit a scaler on train only
    manual_scaler = StandardScaler()
    expected_train_scaled = manual_scaler.fit_transform(train_dict["rna"])
    expected_val_scaled = manual_scaler.transform(val_dict["rna"])
    expected_test_scaled = manual_scaler.transform(test_dict["rna"])
    
    # Assert they are exactly equal
    assert np.allclose(tr_out["rna"], expected_train_scaled)
    assert np.allclose(val_out["rna"], expected_val_scaled)
    assert np.allclose(test_out["rna"], expected_test_scaled)
    
    # Leakage check: changing val_dict shouldn't change train_out
    val_dict_changed = {"rna": np.array([[1000.0]], dtype=np.float32)}
    tr_out_2, _, _, _ = standardize_modalities(
        train_dict, val_dict_changed, None, continuous_modalities=["rna"]
    )
    assert np.allclose(tr_out_2["rna"], expected_train_scaled)


def test_mutation_leakage():
    # Construct a synthetic DataFrame where a mutation column is 0 in training
    # but 1 in the test set.
    data = {
        "time": [10, 20, 30],
        "vital.status": [1, 0, 1],
        "rs_rna1": [1.0, 2.0, 3.0],
        "cn_copy1": [0.5, -0.5, 0.0],
        "mu_mut_leaked": [0, 0, 1], # train (idx 0, 1) is all-zero, test (idx 2) is non-zero
        "mu_mut_clean": [1, 0, 0], # train (idx 0, 1) has non-zero, test is zero
        "pp_prot1": [1.2, 0.8, 1.5],
        "PR.Status": ["Pos", "Neg", "Pos"],
    }
    df = pd.DataFrame(data)
    
    config = {
        "data": {
            "modality_prefixes": {
                "rna": "rs_",
                "cn": "cn_",
                "mutation": "mu_",
                "protein": "pp_",
            },
            "clinical_columns": ["PR.Status"],
            "event_column": "vital.status",
            "time_column": "time",
        }
    }
    
    # Since load_and_separate uses pd.read_csv(data_path), let's write to a temp file
    import tempfile
    import os
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        df.to_csv(tmp.name, index=False)
        tmp_name = tmp.name
        
    try:
        from src.data_pipeline import prepare_fold_data_3way
        data_info = load_and_separate(tmp_name, config=config)
        train_idx = np.array([0, 1])
        val_idx = np.array([0])
        test_idx = np.array([2])
        
        train_ds, val_ds, test_ds = prepare_fold_data_3way(
            data_info, config, train_idx, val_idx, test_idx
        )
        
        # CN has 1 feature, mutations should only keep mu_mut_clean (1 feature). Total DNA dim should be 2.
        # mu_mut_leaked should be filtered out!
        assert train_ds.dna.shape[1] == 2
        assert val_ds.dna.shape[1] == 2
        assert test_ds.dna.shape[1] == 2
    finally:
        try:
            os.remove(tmp_name)
        except Exception:
            pass


def test_clinical_rename_and_numeric_encoding():
    data = {
        "time": [10, 20, 30, 40, 50],
        "vital.status": [1, 0, 1, 0, 1],
        "rs_rna1": [0.0, 10.0, 20.0, 30.0, 40.0],
        "cn_copy1": [0.5, -0.5, 0.0, 0.1, -0.1],
        "mu_mut1": [0, 1, 0, 1, 0],
        "pp_prot1": [1.2, 0.8, 1.5, 1.0, 1.1],
        "PR.Status": [40.0, 50.0, 60.0, np.nan, 70.0],
        "ER.Status": ["A", "B", "A", np.nan, "B"],
    }
    df = pd.DataFrame(data)
    config = {
        "data": {
            "modality_prefixes": {"rna": "rs_", "cn": "cn_", "mutation": "mu_", "protein": "pp_"},
            "clinical_rename": {"PR.Status": "age", "ER.Status": "subtype"},
            "clinical_columns": ["age", "subtype"],
            "clinical_numeric": ["age"],
            "event_column": "vital.status",
            "time_column": "time",
        }
    }

    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        df.to_csv(tmp.name, index=False)
        tmp_name = tmp.name

    try:
        data_info = load_and_separate(tmp_name, config=config)
        assert data_info["clinical_cols"] == ["age", "subtype"]
        assert "age" in data_info["df"].columns
        tr_enc, va_enc, te_enc = encode_clinical_split(
            data_info["df"], ["age", "subtype"],
            np.array([0, 1, 2]), np.array([3]), np.array([4]),
            numeric_cols=["age"],
        )
        # 1 numeric col (age) + 2 one-hot cols (A, B) = 3
        assert tr_enc.shape == (3, 3)
        # val age was NaN -> imputed with train median (50.0) -> standardized to 0.0
        assert np.isclose(va_enc[0, 0], 0.0, atol=1e-6)
        assert np.isclose(te_enc[0, 0], (70.0 - 50.0) / np.std([40.0, 50.0, 60.0]), atol=1e-5)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)

