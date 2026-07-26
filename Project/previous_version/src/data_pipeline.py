"""
data_pipeline.py — Multi-omics data loading, preprocessing, survival time
simulation, and PyTorch Dataset/DataLoader construction.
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

    return {
        "df": df,
        "modality_cols": modality_cols,
        "clinical_cols": clinical_cols,
        "event_col": event_col,
    }


def encode_clinical(df: pd.DataFrame, clinical_cols: list) -> pd.DataFrame:
    clinical_df = df[clinical_cols].copy()
    for col in clinical_cols:
        mode_val = clinical_df[col].mode()[0]
        clinical_df[col] = clinical_df[col].fillna(mode_val)
        le = LabelEncoder()
        clinical_df[col] = le.fit_transform(clinical_df[col].astype(str))

    return clinical_df.astype(np.float32)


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


def simulate_survival_times(
    events: np.ndarray,
    config: dict,
    rng: np.random.RandomState = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.RandomState(42)

    sim_cfg = config["data"]["survival_sim"]
    times = np.zeros(len(events), dtype=np.float32)

    dead_mask = events == 1
    n_dead = dead_mask.sum()
    times[dead_mask] = rng.weibull(sim_cfg["shape_dead"], size=n_dead) * sim_cfg["scale_dead"]

    alive_mask = events == 0
    n_alive = alive_mask.sum()
    times[alive_mask] = rng.weibull(sim_cfg["shape_alive"], size=n_alive) * sim_cfg["scale_alive"]

    times = np.maximum(times, 0.1)
    return times


class MultiOmicsDataset(Dataset):
    def __init__(
        self,
        dna_features: np.ndarray,
        rna_features: np.ndarray,
        protein_features: np.ndarray,
        clinical_features: np.ndarray,
        events: np.ndarray,
        times: np.ndarray,
    ):
        self.dna = torch.tensor(dna_features, dtype=torch.float32)
        self.rna = torch.tensor(rna_features, dtype=torch.float32)
        self.protein = torch.tensor(protein_features, dtype=torch.float32)
        self.clinical = torch.tensor(clinical_features, dtype=torch.float32)
        self.events = torch.tensor(events, dtype=torch.float32)
        self.times = torch.tensor(times, dtype=torch.float32)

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

    clinical_encoded = encode_clinical(df, clinical_cols)

    train_arrays, val_arrays = {}, {}
    for mod, cols in modality_cols.items():
        train_arrays[mod] = df.iloc[train_idx][cols].values.astype(np.float32)
        val_arrays[mod] = df.iloc[val_idx][cols].values.astype(np.float32)

    train_clinical = clinical_encoded.iloc[train_idx].values
    val_clinical = clinical_encoded.iloc[val_idx].values

    train_events = df.iloc[train_idx][event_col].values.astype(np.float32)
    val_events = df.iloc[val_idx][event_col].values.astype(np.float32)

    train_arrays, val_arrays, _, _ = standardize_modalities(
        train_arrays, val_arrays, continuous_modalities=["rna", "protein"]
    )

    train_dna = np.concatenate([train_arrays["cn"], train_arrays["mutation"]], axis=1)
    val_dna = np.concatenate([val_arrays["cn"], val_arrays["mutation"]], axis=1)

    rng = np.random.RandomState(config["data"]["random_seed"])
    all_events = df[event_col].values.astype(np.float32)
    all_times = simulate_survival_times(all_events, config, rng)
    train_times = all_times[train_idx]
    val_times = all_times[val_idx]

    train_dataset = MultiOmicsDataset(
        dna_features=train_dna,
        rna_features=train_arrays["rna"],
        protein_features=train_arrays["protein"],
        clinical_features=train_clinical,
        events=train_events,
        times=train_times,
    )

    val_dataset = MultiOmicsDataset(
        dna_features=val_dna,
        rna_features=val_arrays["rna"],
        protein_features=val_arrays["protein"],
        clinical_features=val_clinical,
        events=val_events,
        times=val_times,
    )

    return train_dataset, val_dataset


def build_dataloaders(
    train_dataset: MultiOmicsDataset,
    val_dataset: MultiOmicsDataset,
    batch_size: int = 64,
) -> tuple:
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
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
