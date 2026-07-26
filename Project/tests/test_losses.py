import pytest
import torch
import numpy as np
from src.losses import CoxPHLoss, OrthogonalityLoss, VariancePreservationLoss, CombinedLoss

def test_cox_ph_loss_normal():
    loss_fn = CoxPHLoss()
    # Batch size 3
    hazard = torch.tensor([0.5, 0.2, 0.8], requires_grad=True)
    times = torch.tensor([10.0, 20.0, 5.0])
    events = torch.tensor([1.0, 0.0, 1.0])
    
    loss = loss_fn(hazard, times, events)
    assert not torch.isnan(loss)
    assert loss.item() > 0
    loss.backward()
    assert hazard.grad is not None

def test_cox_ph_loss_fully_censored():
    loss_fn = CoxPHLoss()
    hazard = torch.tensor([0.5, 0.2, 0.8], requires_grad=True)
    times = torch.tensor([10.0, 20.0, 5.0])
    events = torch.tensor([0.0, 0.0, 0.0]) # Fully censored
    
    loss = loss_fn(hazard, times, events)
    assert loss.item() == 0.0
    assert not torch.isnan(loss)
    loss.backward()
    assert hazard.grad is not None
    assert torch.all(hazard.grad == 0.0)

def test_orthogonality_loss():
    loss_fn = OrthogonalityLoss()
    
    # 1. Deliberately orthogonal embeddings
    z1 = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)
    z2 = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], requires_grad=True)
    loss_orth = loss_fn([z1, z2])
    
    # 2. Correlated/Identical embeddings
    z3 = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)
    z4 = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)
    loss_corr = loss_fn([z3, z4])
    
    assert loss_corr.item() > loss_orth.item()

def test_variance_preservation_loss():
    loss_fn = VariancePreservationLoss(gamma=1.0)
    
    # 1. Std close to 1
    z_std1 = torch.randn(100, 4) # std should be around 1 per dim
    # scale/shift to have exactly std 1
    z_std1 = (z_std1 - z_std1.mean(dim=0)) / z_std1.std(dim=0)
    loss_std1 = loss_fn([z_std1])
    
    # 2. Collapsed embeddings (std close to 0)
    z_collapsed = torch.zeros(100, 4)
    loss_collapsed = loss_fn([z_collapsed])
    
    assert loss_std1.item() < 0.05  # Should be very close to 0
    assert loss_collapsed.item() > 0.9  # Should be close to 1.0 (gamma)

def test_combined_loss():
    combined = CombinedLoss(lambda_orth=2.0, lambda_var=3.0)
    hazard = torch.tensor([0.5, 0.2, 0.8], requires_grad=True)
    times = torch.tensor([10.0, 20.0, 5.0])
    events = torch.tensor([1.0, 0.0, 1.0])
    embeddings = [
        torch.randn(3, 4),
        torch.randn(3, 4),
        torch.randn(3, 4)
    ]
    
    out = combined(hazard, times, events, embeddings)
    assert isinstance(out, dict)
    assert "total" in out
    assert "cox" in out
    assert "orth" in out
    assert "var" in out
    
    expected_total = out["cox"] + 2.0 * out["orth"] + 3.0 * out["var"]
    assert torch.allclose(out["total"], expected_total)
