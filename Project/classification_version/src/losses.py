"""
losses.py — Loss functions for Orthogonal Modality Fusion classification.

Contains:
  1. FocalLoss:          Focal Loss for class-imbalanced binary classification.
  2. OrthogonalityLoss:  Frobenius-norm penalty on Pearson cross-correlation
                         matrices between modality embeddings.
  3. CombinedLoss:       Weighted sum of Focal + Orthogonality losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        loss = alpha_t * focal_weight * bce
        return loss.mean()


class OrthogonalityLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, embeddings: list) -> torch.Tensor:
        n_modalities = len(embeddings)
        batch_size = embeddings[0].shape[0]
        loss = torch.tensor(0.0, device=embeddings[0].device)

        normalized = []
        for z in embeddings:
            z_centered = z - z.mean(dim=0, keepdim=True)
            z_std = z_centered.std(dim=0, keepdim=True) + 1e-8
            normalized.append(z_centered / z_std)

        n_pairs = 0
        for i in range(n_modalities):
            for j in range(i + 1, n_modalities):
                cross_corr = torch.mm(normalized[i].T, normalized[j]) / batch_size
                frob_sq = torch.sum(cross_corr ** 2)
                loss = loss + frob_sq
                n_pairs += 1

        if n_pairs > 0:
            loss = loss / n_pairs

        return loss


class CombinedLoss(nn.Module):
    def __init__(
        self,
        lambda_orth: float = 1.0,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.orth_loss = OrthogonalityLoss()
        self.lambda_orth = lambda_orth

    def forward(
        self,
        logits: torch.Tensor,
        events: torch.Tensor,
        embeddings: list,
    ) -> dict:
        l_focal = self.focal_loss(logits, events)
        l_orth = self.orth_loss(embeddings)
        l_total = l_focal + self.lambda_orth * l_orth

        return {
            "total": l_total,
            "focal": l_focal,
            "orth": l_orth,
        }
