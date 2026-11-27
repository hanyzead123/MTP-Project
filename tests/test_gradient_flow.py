
import pytest
import torch

from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
)

from src.models.standard_mtp import StandardMTPModel
from src.training.losses import mtp_loss


@pytest.fixture
def tiny_mtp(tmp_path):

    torch.manual_seed(42)

    config = GPT2Config(
        vocab_size=32,
        n_positions=16,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=0,
        eos_token_id=1,
    )

    pretrained = GPT2LMHeadModel(config)

    pretrained.save_pretrained(tmp_path)

    return StandardMTPModel(
        tmp_path,
        num_heads=2,
    )


def has_nonzero_gradient(parameters):

    return any(
        p.grad is not None
        and torch.isfinite(p.grad).all().item()
        and torch.count_nonzero(p.grad).item() > 0
        for p in parameters
    )


def test_mtp_gradient_flow(tiny_mtp):

    model = tiny_mtp

    inputs = torch.randint(
        0, 32, (2, 8)
    )

    targets = torch.randint(
        0, 32, (2, 2, 8)
    )

    logits = model(inputs)

    assert logits.shape == (2, 2, 8, 32)

    loss = mtp_loss(
        logits,
        targets,
        head_weights=[1.0, 0.5],
    )

    loss.backward()

    assert has_nonzero_gradient(
        model.model.transformer.parameters()
    )

    assert has_nonzero_gradient(
        model.model.lm_head.parameters()
    )

    assert has_nonzero_gradient(
        model.additional_heads.parameters()
    )


def test_auxiliary_loss_reaches_backbone(tiny_mtp):

    model = tiny_mtp

    model.zero_grad(set_to_none=True)

    inputs = torch.randint(
        0, 32, (2, 8)
    )

    targets = torch.randint(
        0, 32, (2, 2, 8)
    )

    logits = model(inputs)

    # Disable main loss to isolate auxiliary gradients.
    loss = mtp_loss(
        logits,
        targets,
        head_weights=[0.0, 1.0],
    )

    loss.backward()

    assert has_nonzero_gradient(
        model.model.transformer.h.parameters()
    )

    assert has_nonzero_gradient(
        model.additional_heads.parameters()
    )


def test_optimizer_updates_auxiliary_head(tiny_mtp):

    model = tiny_mtp

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    before = (
        model.additional_heads[0]
        .weight.detach().clone()
    )

    inputs = torch.randint(
        0, 32, (2, 8)
    )

    targets = torch.randint(
        0, 32, (2, 2, 8)
    )

    optimizer.zero_grad(set_to_none=True)

    loss = mtp_loss(
        model(inputs),
        targets,
        head_weights=[1.0, 0.5],
    )

    loss.backward()

    optimizer.step()

    after = (
        model.additional_heads[0]
        .weight.detach()
    )

    assert not torch.equal(
        before,
        after,
    )


def test_model_is_causal(tiny_mtp):

    model = tiny_mtp
    model.eval()

    inputs = torch.randint(
        0, 32, (1, 8)
    )

    modified = inputs.clone()

    modified[:, 4:] = (
        modified[:, 4:] + 1
    ) % 32

    with torch.no_grad():

        original_logits = model(inputs)

        modified_logits = model(modified)

    # Changing future input tokens must not affect
    # earlier predictions from either head.
    torch.testing.assert_close(
        original_logits[:, :, :4, :],
        modified_logits[:, :, :4, :],
        rtol=1e-5,
        atol=1e-6,
    )
