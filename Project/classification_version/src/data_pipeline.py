"""
data_pipeline.py — Multi-omics data loading, preprocessing, and PyTorch
Dataset/DataLoader construction for binary mortality classification.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_and_separate(data_path: str, config: dict) -> dict:
    df = pd.read_csv(data_path)
    prefixes = config["data"]["modality_prefixes"]
    clinical_cols = config["data"]["clinical_columns"]
    event_col = config["data"]["event_column"]

    modality_cols = {
        "rna":      [c for c in df.columns if c.startswith(prefixes["rna"])],
        "cn":       [c for c in df.columns if c.startswith(prefixes["cn"])],
        "mutation": [c for c in df.columns if c.startswith(prefixes["mutation"])],
        "protein":  [c for c in df.columns if c.startswith(prefixes["protein"])],
    }

    print("[DATA] Modality feature counts:")
    for name, cols in modality_cols.items():
        print(f"  {name:>10s}: {len(cols)} features")
    print(f"  {'clinical':>10s}: {len(clinical_cols)} features")

    return {
        "df": df,
        "modality_cols": modality_cols,
        "clinical_cols": clinical_cols,
        "event_col": event_col,
    }


def encode_clinical_split(
    df: pd.DataFrame,
    clinical_cols: list,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple:
    train_clinical = df.iloc[train_idx][clinical_cols].copy()
    val_clinical = df.iloc[val_idx][clinical_cols].copy()

    for col in clinical_cols:
        train_mode = train_clinical[col].mode()[0]

        n_train_missing = train_clinical[col].isnull().sum()
        n_val_missing = val_clinical[col].isnull().sum()
        if n_train_missing > 0 or n_val_missing > 0:
            print(f"  [IMPUTE] {col}: train={n_train_missing}, "
                  f"val={n_val_missing} missing -> filled with '{train_mode}'")

        train_clinical[col] = train_clinical[col].fillna(train_mode)
        val_clinical[col] = val_clinical[col].fillna(train_mode)

        le = LabelEncoder()
        le.fit(train_clinical[col].astype(str))

        train_clinical[col] = le.transform(train_clinical[col].astype(str))

        val_str = val_clinical[col].astype(str)
        val_encoded = np.zeros(len(val_str), dtype=int)
        for i, v in enumerate(val_str):
            if v in le.classes_:
                val_encoded[i] = le.transform([v])[0]
            else:
                val_encoded[i] = le.transform([str(train_mode)])[0]
        val_clinical[col] = val_encoded

    return train_clinical.values.astype(np.float32), val_clinical.values.astype(np.float32)


def standardize_modalities(
    train_data: dict,
    val_data: dict = None,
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
        scalers[mod] = scaler

    return train_data, val_data, scalers


def impute_omics_nan(
    train_data: dict,
    val_data: dict = None,
    modalities: list = None,
) -> tuple:
    if modalities is None:
        modalities = list(train_data.keys())

    for mod in modalities:
        if mod not in train_data:
            continue
        n_nan = np.isnan(train_data[mod]).sum()
        if n_nan > 0:
            medians = np.nanmedian(train_data[mod], axis=0)
            medians = np.nan_to_num(medians, nan=0.0)
            mask = np.isnan(train_data[mod])
            train_data[mod] = np.where(mask, medians[np.newaxis, :], train_data[mod])
            print(f"  [NaN] {mod}: imputed {n_nan} NaN values in train with median")

            if val_data is not None and mod in val_data:
                n_nan_val = np.isnan(val_data[mod]).sum()
                if n_nan_val > 0:
                    mask_val = np.isnan(val_data[mod])
                    val_data[mod] = np.where(mask_val, medians[np.newaxis, :], val_data[mod])
                    print(f"  [NaN] {mod}: imputed {n_nan_val} NaN values in val with train median")

    return train_data, val_data


class MultiOmicsDataset(Dataset):
    def __init__(
        self,
        dna_features: np.ndarray,
        rna_features: np.ndarray,
        protein_features: np.ndarray,
        clinical_features: np.ndarray,
        events: np.ndarray,
    ):
        self.dna = torch.tensor(dna_features, dtype=torch.float32)
        self.rna = torch.tensor(rna_features, dtype=torch.float32)
        self.protein = torch.tensor(protein_features, dtype=torch.float32)
        self.clinical = torch.tensor(clinical_features, dtype=torch.float32)
        self.events = torch.tensor(events, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.events)

    def __getitem__(self, idx: int) -> dict:
        return {
            "dna": self.dna[idx],
            "rna": self.rna[idx],
            "protein": self.protein[idx],
            "clinical": self.clinical[idx],
            "event": self.events[idx],
        }


def prepare_fold_data(
    data_info: dict,
    config: dict,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple:
    df = data_info["df"]
    modality_cols = data_info["modality_cols"]
    clinical_cols = data_info["clinical_cols"]
    event_col = data_info["event_col"]

    train_arrays, val_arrays = {}, {}
    for mod, cols in modality_cols.items():
        train_arrays[mod] = df.iloc[train_idx][cols].values.astype(np.float32)
        val_arrays[mod] = df.iloc[val_idx][cols].values.astype(np.float32)

    train_arrays, val_arrays = impute_omics_nan(train_arrays, val_arrays)
    train_arrays, val_arrays, _ = standardize_modalities(
        train_arrays, val_arrays, continuous_modalities=["rna", "protein"]
    )
    train_clinical, val_clinical = encode_clinical_split(
        df, clinical_cols, train_idx, val_idx
    )

    train_dna = np.concatenate([train_arrays["cn"], train_arrays["mutation"]], axis=1)
    val_dna = np.concatenate([val_arrays["cn"], val_arrays["mutation"]], axis=1)

    train_events = df.iloc[train_idx][event_col].values.astype(np.float32)
    val_events = df.iloc[val_idx][event_col].values.astype(np.float32)

    train_dataset = MultiOmicsDataset(
        dna_features=train_dna,
        rna_features=train_arrays["rna"],
        protein_features=train_arrays["protein"],
        clinical_features=train_clinical,
        events=train_events,
    )

    val_dataset = MultiOmicsDataset(
        dna_features=val_dna,
        rna_features=val_arrays["rna"],
        protein_features=val_arrays["protein"],
        clinical_features=val_clinical,
        events=val_events,
    )

    return train_dataset, val_dataset


def build_dataloaders(
    train_dataset: MultiOmicsDataset,
    val_dataset: MultiOmicsDataset,
    batch_size: int = 32,
) -> tuple:
    drop_last = len(train_dataset) > batch_size * 4

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=drop_last
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, drop_last=False
    )
    return train_loader, val_loader


def get_kfold_splitter(config: dict, events: np.ndarray) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=config["training"]["n_folds"],
        shuffle=True,
        random_state=config["data"]["random_seed"],
    )


def print_data_summary(data_info: dict) -> None:
    df = data_info["df"]
    event_col = data_info["event_col"]

    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"  Total patients:    {len(df)}")
    print(f"  Total features:    {len(df.columns)}")
    print(f"  Events (dead):     {(df[event_col] == 1).sum()}")
    print(f"  Censored (alive):  {(df[event_col] == 0).sum()}")
    print(f"  Event rate:        {(df[event_col] == 1).mean():.1%}")
    print("=" * 60)
