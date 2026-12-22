"""
data_pipeline.py — Multi-omics data loading, 3-way (Train/Val/Test) splitting,
One-Hot clinical encoding, ultra-rare feature filtering, and PyTorch Dataset/DataLoader
construction for real overall survival prediction on TCGA datasets.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# ==============================================================================
# 1. Data Loading, Feature Selection & Column Separation
# ==============================================================================

def load_and_separate(data_path: str, config: dict) -> dict:
    """
    Load the TCGA dataset, drop ultra-sparse/zero-variance features,
    and separate columns into modality groups.
    """
    df = pd.read_csv(data_path)
    prefixes = config["data"]["modality_prefixes"]
    clinical_rename = config["data"].get("clinical_rename", {})
    if clinical_rename:
        df = df.rename(columns=clinical_rename)
    clinical_cols = [clinical_rename.get(c, c) for c in config["data"]["clinical_columns"]]
    event_col = config["data"]["event_column"]
    time_col = config["data"]["time_column"]

    if time_col not in df.columns or event_col not in df.columns:
        raise ValueError(f"Dataset must contain '{time_col}' and '{event_col}' columns!")

    mutation_cols = [c for c in df.columns if c.startswith(prefixes["mutation"])]
    modality_cols = {
        "rna":      [c for c in df.columns if c.startswith(prefixes["rna"])],
        "cn":       [c for c in df.columns if c.startswith(prefixes["cn"])],
        "mutation": mutation_cols,
        "protein":  [c for c in df.columns if c.startswith(prefixes["protein"])],
    }

    print("[DATA] Real TCGA Dataset Loaded:", flush=True)
    print(f"  Total samples: {len(df)}", flush=True)
    for name, cols in modality_cols.items():
        print(f"  {name:>10s}: {len(cols)} features", flush=True)
    print(f"  {'clinical':>10s}: {len(clinical_cols)} features", flush=True)
    print(f"  Survival range: [{df[time_col].min():.1f}, {df[time_col].max():.1f}] months", flush=True)

    return {
        "df": df,
        "modality_cols": modality_cols,
        "clinical_cols": clinical_cols,
        "event_col": event_col,
        "time_col": time_col,
    }


# ==============================================================================
# 2. Clinical One-Hot Encoding (Train-Only Fitting)
# ==============================================================================

def encode_clinical_split(
    df: pd.DataFrame,
    clinical_cols: list,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    numeric_cols: list = None,
) -> tuple:
    numeric_set = set(numeric_cols or [])
    num_cols = [c for c in clinical_cols if c in numeric_set]
    cat_cols = [c for c in clinical_cols if c not in numeric_set]

    parts_tr, parts_va, parts_te = [], [], []

    if num_cols:
        tr_num = df.iloc[train_idx][num_cols].apply(pd.to_numeric, errors="coerce")
        va_num = df.iloc[val_idx][num_cols].apply(pd.to_numeric, errors="coerce")
        te_num = df.iloc[test_idx][num_cols].apply(pd.to_numeric, errors="coerce")
        medians = tr_num.median().fillna(0.0)
        scaler = StandardScaler()
        parts_tr.append(scaler.fit_transform(tr_num.fillna(medians).values))
        parts_va.append(scaler.transform(va_num.fillna(medians).values))
        parts_te.append(scaler.transform(te_num.fillna(medians).values))

    if cat_cols:
        tr_cat = df.iloc[train_idx][cat_cols].copy()
        va_cat = df.iloc[val_idx][cat_cols].copy()
        te_cat = df.iloc[test_idx][cat_cols].copy()
        for col in cat_cols:
            train_mode = tr_cat[col].mode()[0] if len(tr_cat[col].mode()) > 0 else "Unknown"
            tr_cat[col] = tr_cat[col].fillna(train_mode).astype(str)
            va_cat[col] = va_cat[col].fillna(train_mode).astype(str)
            te_cat[col] = te_cat[col].fillna(train_mode).astype(str)
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        parts_tr.append(ohe.fit_transform(tr_cat))
        parts_va.append(ohe.transform(va_cat))
        parts_te.append(ohe.transform(te_cat))

    return (
        np.hstack(parts_tr).astype(np.float32),
        np.hstack(parts_va).astype(np.float32),
        np.hstack(parts_te).astype(np.float32),
    )


# ==============================================================================
# 3. Feature Standardization & Robust Imputation
# ==============================================================================

def standardize_modalities(
    train_data: dict,
    val_data: dict = None,
    test_data: dict = None,
    continuous_modalities: list = None,
) -> tuple:
    if continuous_modalities is None:
        continuous_modalities = ["rna", "protein"]

    scalers = {}
    for mod in continuous_modalities:
        scaler = StandardScaler()
        train_data[mod] = scaler.fit_transform(train_data[mod])
        if val_data is not None and mod in val_data:
            val_data[mod] = scaler.transform(val_data[mod])
        if test_data is not None and mod in test_data:
            test_data[mod] = scaler.transform(test_data[mod])
        scalers[mod] = scaler

    return train_data, val_data, test_data, scalers


def impute_omics_nan(
    train_data: dict,
    val_data: dict = None,
    test_data: dict = None,
    modalities: list = None,
) -> tuple:
    if modalities is None:
        modalities = list(train_data.keys())

    for mod in modalities:
        if mod not in train_data or len(train_data[mod]) == 0:
            continue
        n_nan = np.isnan(train_data[mod]).sum()
        if n_nan > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                medians = np.nanmedian(train_data[mod], axis=0)
            medians = np.nan_to_num(medians, nan=0.0)

            mask = np.isnan(train_data[mod])
            train_data[mod] = np.where(mask, medians[np.newaxis, :], train_data[mod])

            if val_data is not None and mod in val_data and len(val_data[mod]) > 0:
                mask_val = np.isnan(val_data[mod])
                val_data[mod] = np.where(mask_val, medians[np.newaxis, :], val_data[mod])

            if test_data is not None and mod in test_data and len(test_data[mod]) > 0:
                mask_test = np.isnan(test_data[mod])
                test_data[mod] = np.where(mask_test, medians[np.newaxis, :], test_data[mod])

    return train_data, val_data, test_data


# ==============================================================================
# 4. PyTorch Dataset
# ==============================================================================

class MultiOmicsDataset(Dataset):
    def __init__(
        self,
        dna_features: np.ndarray,
        rna_features: np.ndarray,
        protein_features: np.ndarray,
        clinical_features: np.ndarray,
        events: np.ndarray,
        times: np.ndarray,
        has_protein: np.ndarray = None,
    ):
        self.dna = torch.tensor(dna_features, dtype=torch.float32)
        self.rna = torch.tensor(rna_features, dtype=torch.float32)
        self.protein = torch.tensor(protein_features, dtype=torch.float32)
        self.clinical = torch.tensor(clinical_features, dtype=torch.float32)
        self.events = torch.tensor(events, dtype=torch.float32)
        self.times = torch.tensor(times, dtype=torch.float32)
        if has_protein is None:
            self.has_protein = torch.tensor((np.abs(protein_features).sum(axis=1) > 1e-7).astype(np.float32))
        else:
            self.has_protein = torch.tensor(has_protein, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.events)

    def __getitem__(self, idx: int) -> dict:
        return {
            "dna": self.dna[idx],
            "rna": self.rna[idx],
            "protein": self.protein[idx],
            "clinical": self.clinical[idx],
            "event": self.events[idx],
            "time": self.times[idx],
            "has_protein": self.has_protein[idx],
        }


# ==============================================================================
# 5. Data Preparation
# ==============================================================================

def prepare_fold_data_3way(
    data_info: dict,
    config: dict,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple:
    df = data_info["df"]
    modality_cols = data_info["modality_cols"]
    clinical_cols = data_info["clinical_cols"]
    event_col = data_info["event_col"]
    time_col = data_info["time_col"]

    train_arrays, val_arrays, test_arrays = {}, {}, {}
    
    # Filter mutation columns strictly on train_idx
    mutation_cols = modality_cols.get("mutation", [])
    valid_mutation_cols = []
    if len(mutation_cols) > 0:
        train_df_mut = df.iloc[train_idx][mutation_cols]
        for col in mutation_cols:
            val_series = train_df_mut[col].dropna()
            if len(val_series) > 0 and (val_series != 0).sum() >= 1:
                valid_mutation_cols.append(col)
                
    for mod, cols in modality_cols.items():
        use_cols = valid_mutation_cols if mod == "mutation" else cols
        if len(use_cols) > 0:
            train_arrays[mod] = df.iloc[train_idx][use_cols].values.astype(np.float32)
            val_arrays[mod] = df.iloc[val_idx][use_cols].values.astype(np.float32)
            test_arrays[mod] = df.iloc[test_idx][use_cols].values.astype(np.float32)
        else:
            train_arrays[mod] = np.zeros((len(train_idx), 1), dtype=np.float32)
            val_arrays[mod] = np.zeros((len(val_idx), 1), dtype=np.float32)
            test_arrays[mod] = np.zeros((len(test_idx), 1), dtype=np.float32)

    train_arrays, val_arrays, test_arrays = impute_omics_nan(
        train_arrays, val_arrays, test_arrays
    )

    nonneg_rna = (train_arrays["rna"] >= 0).all(axis=0)
    if np.any(nonneg_rna):
        for arr_dict in (train_arrays, val_arrays, test_arrays):
            arr_dict["rna"][:, nonneg_rna] = np.log2(np.maximum(arr_dict["rna"][:, nonneg_rna], 0.0) + 1.0)

    train_arrays, val_arrays, test_arrays, _ = standardize_modalities(
        train_arrays, val_arrays, test_arrays, continuous_modalities=["rna", "protein"]
    )

    for mod in ("rna", "protein"):
        train_arrays[mod] = np.clip(train_arrays[mod], -5.0, 5.0)
        val_arrays[mod] = np.clip(val_arrays[mod], -5.0, 5.0)
        test_arrays[mod] = np.clip(test_arrays[mod], -5.0, 5.0)

    train_clinical, val_clinical, test_clinical = encode_clinical_split(
        df, clinical_cols, train_idx, val_idx, test_idx,
        numeric_cols=config["data"].get("clinical_numeric", []),
    )

    train_dna = np.concatenate([train_arrays["cn"], train_arrays["mutation"]], axis=1)
    val_dna = np.concatenate([val_arrays["cn"], val_arrays["mutation"]], axis=1)
    test_dna = np.concatenate([test_arrays["cn"], test_arrays["mutation"]], axis=1)

    all_events = df[event_col].values.astype(np.float32)
    all_times = df[time_col].values.astype(np.float32)

    train_dataset = MultiOmicsDataset(
        dna_features=train_dna,
        rna_features=train_arrays["rna"],
        protein_features=train_arrays["protein"],
        clinical_features=train_clinical,
        events=all_events[train_idx],
        times=all_times[train_idx],
    )

    val_dataset = MultiOmicsDataset(
        dna_features=val_dna,
        rna_features=val_arrays["rna"],
        protein_features=val_arrays["protein"],
        clinical_features=val_clinical,
        events=all_events[val_idx],
        times=all_times[val_idx],
    )

    test_dataset = MultiOmicsDataset(
        dna_features=test_dna,
        rna_features=test_arrays["rna"],
        protein_features=test_arrays["protein"],
        clinical_features=test_clinical,
        events=all_events[test_idx],
        times=all_times[test_idx],
    )

    return train_dataset, val_dataset, test_dataset


def build_dataloaders(
    train_dataset: MultiOmicsDataset,
    val_dataset: MultiOmicsDataset,
    test_dataset: MultiOmicsDataset = None,
    batch_size: int = 64,
) -> tuple:
    drop_last = len(train_dataset) > batch_size * 4

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=drop_last
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, drop_last=False
    )
    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, drop_last=False
        )

    return train_loader, val_loader, test_loader


def get_kfold_splitter(config: dict, events: np.ndarray) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=config["training"]["n_folds"],
        shuffle=True,
        random_state=config["data"]["random_seed"],
    )


def print_data_summary(data_info: dict) -> None:
    df = data_info["df"]
    event_col = data_info["event_col"]
    time_col = data_info["time_col"]

    print("=" * 60, flush=True)
    print("DATASET SUMMARY", flush=True)
    print("=" * 60, flush=True)
    print(f"  Total patients:    {len(df)}", flush=True)
    print(f"  Total features:    {len(df.columns)}", flush=True)
    print(f"  Events (dead):     {(df[event_col] == 1).sum()}", flush=True)
    print(f"  Censored (alive):  {(df[event_col] == 0).sum()}", flush=True)
    print(f"  Event rate:        {(df[event_col] == 1).mean():.1%}", flush=True)
    print(f"  Survival range:    [{df[time_col].min():.1f}, {df[time_col].max():.1f}] months", flush=True)
    print("=" * 60, flush=True)
