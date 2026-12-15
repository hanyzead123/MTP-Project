import math

import torch

from src.training.losses import ntp_loss


def compute_adaptive_weight(
    primary_norm,
    auxiliary_norm,
    target_ratio=0.05,
    max_weight=0.5,
    epsilon=1e-8,
):

    if not math.isfinite(target_ratio) or target_ratio < 0:
        raise ValueError(
            "target_ratio must be finite and non-negative"
        )

    if not math.isfinite(max_weight) or max_weight < 0:
        raise ValueError(
            "max_weight must be finite and non-negative"
        )

    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(
            "epsilon must be finite and positive"
        )

    primary_norm = primary_norm.detach().float()
    auxiliary_norm = auxiliary_norm.detach().float()

    weight = (
        target_ratio
        * primary_norm
        / (auxiliary_norm + epsilon)
    )

    return weight.clamp(
        min=0.0,
        max=max_weight,
    )


def adaptive_mtp_loss(
    logits,
    targets,
    hidden_states,
    target_ratio=0.05,
    max_weight=0.5,
    epsilon=1e-8,
):

    if logits.ndim != 4:
        raise ValueError(
            "Expected logits with shape [B, K, T, V]"
        )

    if logits.size(1) != 2:
        raise ValueError(
            "Adaptive MTP currently requires exactly two heads"
        )

    primary_loss = ntp_loss(
        logits[:, 0],
        targets[:, 0],
    )

    auxiliary_loss = ntp_loss(
        logits[:, 1],
        targets[:, 1],
    )

    primary_gradient = torch.autograd.grad(
        primary_loss,
        hidden_states,
        retain_graph=True,
        create_graph=False,
    )[0]

    auxiliary_gradient = torch.autograd.grad(
        auxiliary_loss,
        hidden_states,
        retain_graph=True,
        create_graph=False,
    )[0]

    primary_gradient = (
        primary_gradient.detach().float()
    )

    auxiliary_gradient = (
        auxiliary_gradient.detach().float()
    )

    primary_norm = torch.linalg.vector_norm(
        primary_gradient
    )

    auxiliary_norm = torch.linalg.vector_norm(
        auxiliary_gradient
    )

    weight = compute_adaptive_weight(
        primary_norm,
        auxiliary_norm,
        target_ratio=target_ratio,
        max_weight=max_weight,
        epsilon=epsilon,
    )

    cosine_similarity = (
        (primary_gradient * auxiliary_gradient).sum()
        / (
            primary_norm * auxiliary_norm
        ).clamp_min(epsilon)
    ).clamp(-1.0, 1.0)

    total_loss = (
        primary_loss
        + weight * auxiliary_loss
    )

    weighted_ratio = (
        weight * auxiliary_norm
        / primary_norm.clamp_min(epsilon)
    )

    details = {
        "primary_loss": primary_loss.detach(),
        "auxiliary_loss": auxiliary_loss.detach(),
        "auxiliary_weight": weight.detach(),
        "primary_gradient_norm": primary_norm.detach(),
        "auxiliary_gradient_norm": auxiliary_norm.detach(),
        "gradient_cosine": cosine_similarity.detach(),
        "weighted_gradient_ratio": weighted_ratio.detach(),
    }

    return total_loss, details