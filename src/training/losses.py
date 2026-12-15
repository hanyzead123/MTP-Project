
import math

import torch
import torch.nn.functional as F


def ntp_loss(logits, targets):

    if logits.shape[:-1] != targets.shape:
        raise ValueError(
            "Logits and targets shapes do not match"
        )

    flat_logits = logits.reshape(
        -1, logits.size(-1)
    )

    flat_targets = targets.reshape(-1)

    valid_count = (
        flat_targets != -100
    ).sum()

    loss_sum = F.cross_entropy(
        flat_logits,
        flat_targets,
        ignore_index=-100,
        reduction="sum",
    )

    # Prevent NaN when all targets are masked.
    return loss_sum / valid_count.clamp_min(1)


def mtp_loss(
    logits,
    targets,
    head_weights=None,
    return_details=False,
):
    """
    logits:  [B, K, T, V]
    targets: [B, K, T]
    """

    if logits.ndim != 4:
        raise ValueError(
            "MTP logits must have four dimensions"
        )

    if logits.shape[:-1] != targets.shape:
        raise ValueError(
            "MTP logits and targets shapes do not match"
        )

    num_heads = logits.size(1)

    if head_weights is None:
        head_weights = [1.0] * num_heads

    if len(head_weights) != num_heads:
        raise ValueError(
            "One weight is required per prediction head"
        )

    if any(
        not math.isfinite(w) or w < 0
        for w in head_weights
    ):
        raise ValueError(
            "Head weights must be finite and non-negative"
        )

    if not any(w > 0 for w in head_weights):
        raise ValueError(
            "At least one head weight must be positive"
        )

    head_losses = []

    for head_index in range(num_heads):

        loss = ntp_loss(
            logits[:, head_index, :, :],
            targets[:, head_index, :],
        )

        head_losses.append(loss)

    total_loss = sum(
        weight * loss
        for weight, loss in zip(
            head_weights,
            head_losses,
        )
    )

    if return_details:

        return total_loss, {
            f"head_{i + 1}_loss": loss.detach().item()
            for i, loss in enumerate(head_losses)
        }

    return total_loss





def build_loss(config):

    model_name = config["model"]["name"]

    if model_name == "base_ntp":

        def loss_fn(outputs, targets):

            return ntp_loss(
                outputs,
                targets[:, 0, :],
            )

        return loss_fn

    elif model_name in ("standard_mtp", "improved_mtp"):

        head_weights = config["loss"]["head_weights"]

        def loss_fn(outputs, targets):

            return mtp_loss(
                outputs,
                targets,
                head_weights=head_weights,
            )

        return loss_fn

    else:

        raise ValueError(
            f"Unsupported loss for model: {model_name}"
        )
