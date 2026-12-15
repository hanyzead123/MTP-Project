import pytest
import torch

from src.models.improved_mtp import ImprovedMTPModel
from src.training.losses import ntp_loss
from src.utils.paths import PROJECT_ROOT


@pytest.fixture(scope="module")
def model():

    instance = ImprovedMTPModel(
        PROJECT_ROOT / "pretrained/gpt2-small",
        num_heads=2,
    )

    instance.eval()

    return instance


def test_parameter_count(model):

    assert model.count_parameters() == 125029632


def test_output_shape(model):

    inputs = torch.randint(0, 50257, (1, 8))

    with torch.no_grad():
        outputs = model(inputs)

    assert outputs.shape == (1, 2, 8, 50257)


def test_identity_initialization(model):

    weight = model.future_transforms[0].weight

    torch.testing.assert_close(
        weight,
        torch.eye(
            weight.shape[0],
            dtype=weight.dtype,
            device=weight.device,
        ),
    )


def test_initial_head_equivalence(model):

    inputs = torch.randint(0, 50257, (1, 8))

    with torch.no_grad():
        outputs = model(inputs)

    torch.testing.assert_close(
        outputs[:, 0],
        outputs[:, 1],
    )


def test_auxiliary_gradient_flow(model):

    model.zero_grad(set_to_none=True)

    inputs = torch.randint(0, 50257, (1, 8))
    targets = torch.randint(0, 50257, (1, 8))

    outputs = model(inputs)

    loss = ntp_loss(outputs[:, 1], targets)

    loss.backward()

    transform_gradient = (
        model.future_transforms[0].weight.grad
    )

    projection_gradient = model.model.lm_head.weight.grad

    assert transform_gradient is not None
    assert projection_gradient is not None

    assert transform_gradient.abs().sum().item() > 0
    assert projection_gradient.abs().sum().item() > 0

    backbone_gradient = (
        model.model.transformer.h[0].attn.c_attn.weight.grad
    )

    assert backbone_gradient is not None
    assert backbone_gradient.abs().sum().item() > 0

    model.zero_grad(set_to_none=True)


def test_primary_loss_does_not_train_future_transform(model):

    model.zero_grad(set_to_none=True)

    inputs = torch.randint(0, 50257, (1, 8))
    targets = torch.randint(0, 50257, (1, 8))

    outputs = model(inputs)

    loss = ntp_loss(outputs[:, 0], targets)

    loss.backward()

    gradient = model.future_transforms[0].weight.grad

    assert gradient is None or torch.count_nonzero(
        gradient
    ).item() == 0

    model.zero_grad(set_to_none=True)


def test_causal_behavior(model):

    inputs_a = torch.randint(0, 50257, (1, 8))

    inputs_b = inputs_a.clone()

    inputs_b[:, 4:] = (
        inputs_b[:, 4:] + 1
    ) % 50257

    with torch.no_grad():

        outputs_a = model(inputs_a)
        outputs_b = model(inputs_b)

    torch.testing.assert_close(
        outputs_a[:, :, :4],
        outputs_b[:, :, :4],
        atol=1e-4,
        rtol=1e-4,
    )