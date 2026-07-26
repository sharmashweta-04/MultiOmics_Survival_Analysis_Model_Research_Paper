"""
losses.py — Loss functions for Orthogonal Modality Fusion survival analysis.
"""

import torch
import torch.nn as nn


class CoxPHLoss(nn.Module):
    """
    Negative Cox Partial Log-Likelihood Loss.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        hazard: torch.Tensor,
        times: torch.Tensor,
        events: torch.Tensor,
    ) -> torch.Tensor:
        sorted_indices = torch.argsort(times, descending=True)
        sorted_hazard = hazard[sorted_indices]
        sorted_events = events[sorted_indices]

        exp_hazard = torch.exp(sorted_hazard)
        cumsum_exp_hazard = torch.cumsum(exp_hazard, dim=0)
        log_cumsum = torch.log(cumsum_exp_hazard + 1e-7)

        partial_ll = sorted_hazard - log_cumsum
        n_events = sorted_events.sum()
        if n_events == 0:
            return torch.tensor(0.0, device=hazard.device, requires_grad=True)

        loss = -torch.sum(partial_ll * sorted_events) / n_events
        return loss


class OrthogonalityLoss(nn.Module):
    """
    Orthogonality Penalty Loss via Frobenius norm of cross-correlation matrices.
    """

    def __init__(self):
        super().__init__()

    def forward(self, embeddings: list) -> torch.Tensor:
        n_modalities = len(embeddings)
        batch_size = embeddings[0].shape[0]
        loss = torch.tensor(0.0, device=embeddings[0].device)

        centered = [z - z.mean(dim=0, keepdim=True) for z in embeddings]

        n_pairs = 0
        for i in range(n_modalities):
            for j in range(i + 1, n_modalities):
                cross_corr = torch.mm(centered[i].T, centered[j])
                frob_sq = torch.sum(cross_corr ** 2) / (batch_size ** 2)
                loss = loss + frob_sq
                n_pairs += 1

        if n_pairs > 0:
            loss = loss / n_pairs

        return loss


class CombinedLoss(nn.Module):
    """
    Combined loss: Cox PH + λ · Orthogonality Penalty.
    """

    def __init__(self, lambda_orth: float = 0.1):
        super().__init__()
        self.cox_loss = CoxPHLoss()
        self.orth_loss = OrthogonalityLoss()
        self.lambda_orth = lambda_orth

    def forward(
        self,
        hazard: torch.Tensor,
        times: torch.Tensor,
        events: torch.Tensor,
        embeddings: list,
    ) -> dict:
        l_cox = self.cox_loss(hazard, times, events)
        l_orth = self.orth_loss(embeddings)
        l_total = l_cox + self.lambda_orth * l_orth

        return {
            "total": l_total,
            "cox": l_cox,
            "orth": l_orth,
        }
