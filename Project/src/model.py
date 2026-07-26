"""
model.py — Deep Holistic Orthogonal Fusion Network, Attention Fusion Baseline,
PCA-Cox Baseline, and Naive Concat Baseline for multi-omics survival analysis.
"""

import torch
import torch.nn as nn
import numpy as np


class ModalityEncoder(nn.Module):
    """
    A modality-specific encoder that maps high-dimensional input features
    to a compact embedding space.
    """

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
    """
    Encoder for One-Hot encoded clinical features.
    """

    def __init__(
        self,
        input_dim: int = 16,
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
    """
    Fusion head that maps the concatenated multi-modal embedding to a single
    scalar log-hazard ratio for Cox PH survival prediction.
    """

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
    """
    Deep Holistic Orthogonal Fusion (DHOF) Network for Survival Analysis.
    """

    def __init__(
        self,
        dna_input_dim: int = 1109,
        rna_input_dim: int = 604,
        protein_input_dim: int = 198,
        clinical_input_dim: int = 16,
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

    def forward(
        self,
        dna: torch.Tensor,
        rna: torch.Tensor,
        protein: torch.Tensor,
        clinical: torch.Tensor,
        has_protein: torch.Tensor = None,
        strategy: str = "zero_impute",
    ) -> dict:
        z_dna = self.dna_encoder(dna)
        z_rna = self.rna_encoder(rna)
        z_protein = self.protein_encoder(protein)
        z_clinical = self.clinical_encoder(clinical)

        if strategy == "mask_aware" and has_protein is not None:
            z_protein = z_protein * has_protein.unsqueeze(1)

        z_fused = torch.cat([z_dna, z_rna, z_protein, z_clinical], dim=1)
        hazard = self.fusion_head(z_fused)

        return {
            "hazard": hazard,
            "z_dna": z_dna,
            "z_rna": z_rna,
            "z_protein": z_protein,
            "z_clinical": z_clinical,
            "embeddings": [z_dna, z_rna, z_protein],
        }

    def compute_feature_importance(
        self,
        dna: torch.Tensor,
        rna: torch.Tensor,
        protein: torch.Tensor,
        clinical: torch.Tensor,
    ) -> dict:
        """
        Compute gradient-based feature attribution for biological interpretability.
        """
        dna.requires_grad_(True)
        rna.requires_grad_(True)
        protein.requires_grad_(True)

        output = self.forward(dna, rna, protein, clinical)
        hazard = output["hazard"].sum()
        hazard.backward()

        return {
            "dna_importance": dna.grad.abs().mean(dim=0).cpu().numpy(),
            "rna_importance": rna.grad.abs().mean(dim=0).cpu().numpy(),
            "protein_importance": protein.grad.abs().mean(dim=0).cpu().numpy(),
        }

    def get_modality_names(self) -> list:
        return ["DNA", "RNA", "Protein"]


class ConcatBaselineNetwork(nn.Module):
    """
    Naive Concatenation Deep Baseline Model.
    Concatenates all raw modality features directly into a single MLP head
    with identical capacity, but without separate encoders or orthogonality penalty.
    """

    def __init__(
        self,
        total_input_dim: int,
        hidden_dims: list = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        layers = []
        prev_dim = total_input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(
        self,
        dna: torch.Tensor,
        rna: torch.Tensor,
        protein: torch.Tensor,
        clinical: torch.Tensor,
    ) -> dict:
        x_all = torch.cat([dna, rna, protein, clinical], dim=1)
        hazard = self.network(x_all).squeeze(-1)
        return {"hazard": hazard}


class AttentionFusionBaselineNetwork(nn.Module):
    """
    Attention-Guided Multi-Omics Fusion Baseline (e.g. MOGONet / PathFormer style).
    Uses self-attention across modality-specific embeddings to dynamically weigh
    modalities per patient before prediction.
    """

    def __init__(
        self,
        dna_input_dim: int,
        rna_input_dim: int,
        protein_input_dim: int,
        clinical_input_dim: int,
        hidden_dims: list = None,
        embedding_dim: int = 16,
        clinical_embedding_dim: int = 8,
        dropout: float = 0.3,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]

        self.dna_enc = ModalityEncoder(
            input_dim=dna_input_dim,
            hidden_dims=hidden_dims,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.rna_enc = ModalityEncoder(
            input_dim=rna_input_dim,
            hidden_dims=hidden_dims,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.prot_enc = ModalityEncoder(
            input_dim=protein_input_dim,
            hidden_dims=hidden_dims,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.clin_enc = ClinicalEncoder(
            input_dim=clinical_input_dim,
            embedding_dim=clinical_embedding_dim,
            dropout=dropout,
        )

        # In DHOF: Clinical embedding is clinical_embedding_dim, others are embedding_dim.
        # Since self-attention expects the same embed_dim across sequence items, we project the clinical embedding
        # from clinical_embedding_dim to embedding_dim.
        self.clin_proj = nn.Linear(clinical_embedding_dim, embedding_dim) if clinical_embedding_dim != embedding_dim else nn.Identity()

        self.attn = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=4, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(embedding_dim * 4, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        dna: torch.Tensor,
        rna: torch.Tensor,
        protein: torch.Tensor,
        clinical: torch.Tensor,
    ) -> dict:
        z_d = self.dna_enc(dna).unsqueeze(1)
        z_r = self.rna_enc(rna).unsqueeze(1)
        z_p = self.prot_enc(protein).unsqueeze(1)
        
        z_c_raw = self.clin_enc(clinical)
        z_c = self.clin_proj(z_c_raw).unsqueeze(1)

        seq = torch.cat([z_d, z_r, z_p, z_c], dim=1)  # [B, 4, D]
        attn_out, _ = self.attn(seq, seq, seq)
        fused = attn_out.reshape(seq.shape[0], -1)
        hazard = self.head(fused).squeeze(-1)
        return {"hazard": hazard}


def build_model(
    config: dict, dna_dim: int, rna_dim: int, protein_dim: int, clinical_dim: int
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
