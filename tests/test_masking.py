
import torch
import torch.nn.functional as F

from src.training.losses import (
    ntp_loss,
    mtp_loss,
)


def test_ntp_ignores_invalid_targets():

    logits = torch.tensor([
        [
            [2.0, 1.0, 0.0],
            [0.0, 2.0, 1.0],
            [1.0, 0.0, 2.0],
        ]
    ])

    targets = torch.tensor([
        [0, -100, 2]
    ])

    actual = ntp_loss(
        logits,
        targets,
    )

    expected = F.cross_entropy(
        logits[0, [0, 2]],
        torch.tensor([0, 2]),
    )

    assert torch.allclose(
        actual,
        expected,
    )


def test_mtp_weighted_loss():

    torch.manual_seed(42)

    logits = torch.randn(
        1, 2, 4, 10
    )

    targets = torch.tensor([
        [
            [1, 2, 3, -100],
            [2, 3, -100, -100],
        ]
    ])

    actual = mtp_loss(
        logits,
        targets,
        head_weights=[1.0, 0.5],
    )

    expected_head1 = F.cross_entropy(
        logits[0, 0, :3],
        torch.tensor([1, 2, 3]),
    )

    expected_head2 = F.cross_entropy(
        logits[0, 1, :2],
        torch.tensor([2, 3]),
    )

    expected = (
        expected_head1
        + 0.5 * expected_head2
    )

    assert torch.allclose(
        actual,
        expected,
    )


def test_masked_positions_have_zero_gradient():

    logits = torch.randn(
        1, 2, 3, 5,
        requires_grad=True,
    )

    targets = torch.tensor([
        [
            [1, 2, -100],
            [2, -100, -100],
        ]
    ])

    loss = mtp_loss(
        logits,
        targets,
        head_weights=[1.0, 0.5],
    )

    loss.backward()

    invalid = targets == -100

    assert torch.all(
        logits.grad[invalid] == 0
    )

    assert torch.count_nonzero(
        logits.grad[~invalid]
    ) > 0


def test_fully_masked_head_is_finite():

    logits = torch.randn(
        1, 2, 3, 5,
        requires_grad=True,
    )

    targets = torch.tensor([
        [
            [1, 2, 3],
            [-100, -100, -100],
        ]
    ])

    loss = mtp_loss(
        logits,
        targets,
        head_weights=[1.0, 0.5],
    )

    assert torch.isfinite(loss)

    loss.backward()

    assert torch.all(
        logits.grad[:, 1] == 0
    )
