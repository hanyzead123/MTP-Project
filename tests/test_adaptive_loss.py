import pytest
import torch

from src.training.adaptive_loss import (
    compute_adaptive_weight,
    adaptive_mtp_loss,
)


def test_weight_calculation():

    weight = compute_adaptive_weight(
        torch.tensor(10.0),
        torch.tensor(20.0),
        target_ratio=0.1,
    )

    assert weight.item() == pytest.approx(0.05)


def test_weight_cap():

    weight = compute_adaptive_weight(
        torch.tensor(100.0),
        torch.tensor(1.0),
        target_ratio=0.1,
        max_weight=0.5,
    )

    assert weight.item() == pytest.approx(0.5)


def test_zero_auxiliary_norm():

    weight = compute_adaptive_weight(
        torch.tensor(10.0),
        torch.tensor(0.0),
    )

    assert torch.isfinite(weight)


def test_zero_primary_norm():

    weight = compute_adaptive_weight(
        torch.tensor(0.0),
        torch.tensor(10.0),
    )

    assert weight.item() == 0.0


def test_weight_is_detached():

    weight = compute_adaptive_weight(
        torch.tensor(10.0, requires_grad=True),
        torch.tensor(20.0, requires_grad=True),
    )

    assert not weight.requires_grad


def test_adaptive_gradient_flow():

    torch.manual_seed(42)

    hidden = torch.randn(
        2, 8, 16,
        requires_grad=True,
    )

    primary_head = torch.nn.Linear(16, 32)

    future_transform = torch.nn.Linear(
        16, 16, bias=False
    )

    logits = torch.stack([
        primary_head(hidden),
        primary_head(future_transform(hidden)),
    ], dim=1)

    targets = torch.randint(
        0, 32, (2, 2, 8)
    )

    loss, details = adaptive_mtp_loss(
        logits,
        targets,
        hidden,
        target_ratio=0.05,
    )

    assert torch.isfinite(loss)

    loss.backward()

    assert hidden.grad is not None

    assert primary_head.weight.grad is not None

    assert future_transform.weight.grad is not None

    assert (
        future_transform.weight.grad
        .abs().sum().item() > 0
    )

    assert (
        details["weighted_gradient_ratio"].item()
        <= 0.05001
    )


def test_invalid_ratio():

    with pytest.raises(ValueError):

        compute_adaptive_weight(
            torch.tensor(10.0),
            torch.tensor(20.0),
            target_ratio=-0.1,
        )
