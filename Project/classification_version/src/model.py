"""
model.py — Deep Holistic Orthogonal Fusion Network for multi-omics
mortality classification.
"""

import torch
import torch.nn as nn


class ModalityEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list = None,
        embedding_dim: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128]

        layers = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, embedding_dim))
        self.encoder = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class ClinicalEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 4,
        embedding_dim: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(32, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class FusionHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x).squeeze(-1)


class OrthogonalFusionNetwork(nn.Module):
    def __init__(
        self,
        dna_input_dim: int = 1109,
        rna_input_dim: int = 604,
        protein_input_dim: int = 223,
        clinical_input_dim: int = 4,
        hidden_dims: list = None,
        embedding_dim: int = 32,
        clinical_embedding_dim: int = 16,
        fusion_hidden: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128]

        self.dna_encoder = ModalityEncoder(
            input_dim=dna_input_dim,
            hidden_dims=hidden_dims,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.rna_encoder = ModalityEncoder(
            input_dim=rna_input_dim,
            hidden_dims=hidden_dims,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.protein_encoder = ModalityEncoder(
            input_dim=protein_input_dim,
            hidden_dims=hidden_dims,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.clinical_encoder = ClinicalEncoder(
            input_dim=clinical_input_dim,
            embedding_dim=clinical_embedding_dim,
            dropout=dropout,
        )

        fusion_input_dim = 3 * embedding_dim + clinical_embedding_dim
        self.fusion_head = FusionHead(
            input_dim=fusion_input_dim,
            hidden_dim=fusion_hidden,
            dropout=dropout,
        )

        self.embedding_dim = embedding_dim
        self.clinical_embedding_dim = clinical_embedding_dim
        self.n_omics_modalities = 3

    def forward(
        self,
        dna: torch.Tensor,
        rna: torch.Tensor,
        protein: torch.Tensor,
        clinical: torch.Tensor,
    ) -> dict:
        z_dna = self.dna_encoder(dna)
        z_rna = self.rna_encoder(rna)
        z_protein = self.protein_encoder(protein)
        z_clinical = self.clinical_encoder(clinical)

        z_fused = torch.cat([z_dna, z_rna, z_protein, z_clinical], dim=1)
        logit = self.fusion_head(z_fused)

        return {
            "logit": logit,
            "z_dna": z_dna,
            "z_rna": z_rna,
            "z_protein": z_protein,
            "z_clinical": z_clinical,
            "embeddings": [z_dna, z_rna, z_protein],
        }

    def get_modality_names(self) -> list:
        return ["DNA", "RNA", "Protein"]


def build_model(
    config: dict, dna_dim: int, rna_dim: int, protein_dim: int, clinical_dim: int = 4
) -> OrthogonalFusionNetwork:
    model_cfg = config["model"]
    return OrthogonalFusionNetwork(
        dna_input_dim=dna_dim,
        rna_input_dim=rna_dim,
        protein_input_dim=protein_dim,
        clinical_input_dim=clinical_dim,
        hidden_dims=model_cfg["hidden_dims"],
        embedding_dim=model_cfg["embedding_dim"],
        clinical_embedding_dim=model_cfg["clinical_embedding_dim"],
        fusion_hidden=model_cfg["fusion_hidden"],
        dropout=model_cfg["dropout"],
    )
