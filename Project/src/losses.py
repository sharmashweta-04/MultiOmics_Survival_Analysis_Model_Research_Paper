"""
losses.py — Loss functions for Orthogonal Modality Fusion survival analysis.

Contains:
  1. CoxPHLoss:                  Cox Partial Log-Likelihood for survival prediction.
  2. OrthogonalityLoss:          Frobenius-norm penalty on Pearson cross-correlation
                                 matrices between modality embeddings.
  3. VariancePreservationLoss:   VICReg-style variance preservation penalty to
                                 prevent embedding collapse (Fixes Point #4).
  4. CombinedLoss:               Weighted sum of Cox PH + Orthogonality + Variance losses.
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
    Orthogonality Penalty Loss via Frobenius norm of Pearson cross-correlation
    matrices between modality embeddings.
    """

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


class VariancePreservationLoss(nn.Module):
    """
    VICReg-style Variance Preservation Loss.

    Forces per-dimension standard deviation of embeddings to be close to 1,
    preventing degenerate embedding collapse (Fixes Point #4).

    Formula:
        L_var = (1 / M) \sum_{m=1}^M \mean(\max(0, 1 - \sqrt{\Var(Z_m) + \epsilon}))
    """

    def __init__(self, gamma: float = 1.0, eps: float = 1e-4):
        super().__init__()
        self.gamma = gamma
        self.eps = eps

    def forward(self, embeddings: list) -> torch.Tensor:
        loss = torch.tensor(0.0, device=embeddings[0].device)
        n_modalities = len(embeddings)

        for z in embeddings:
            std_z = torch.sqrt(z.var(dim=0) + self.eps)
            var_loss = torch.mean(torch.relu(self.gamma - std_z))
            loss = loss + var_loss

        return loss / n_modalities


class CombinedLoss(nn.Module):
    """
    Combined loss: Cox PH + \lambda_orth * Orthogonality + \lambda_var * Variance.
    """

    def __init__(
        self,
        lambda_orth: float = 1.0,
        lambda_var: float = 1.0,
    ):
        super().__init__()
        self.cox_loss = CoxPHLoss()
        self.orth_loss = OrthogonalityLoss()
        self.var_loss = VariancePreservationLoss()
        self.lambda_orth = lambda_orth
        self.lambda_var = lambda_var

    def forward(
        self,
        hazard: torch.Tensor,
        times: torch.Tensor,
        events: torch.Tensor,
        embeddings: list,
    ) -> dict:
        l_cox = self.cox_loss(hazard, times, events)
        l_orth = self.orth_loss(embeddings)
        l_var = self.var_loss(embeddings)

        l_total = l_cox + self.lambda_orth * l_orth + self.lambda_var * l_var

        return {
            "total": l_total,
            "cox": l_cox,
            "orth": l_orth,
            "var": l_var,
        }
