import pytest
import torch

from src.evaluation.metrics import MetricsTracker


def test_top5_accuracy():

    logits = torch.tensor([
        [
            [6., 5., 4., 3., 2., 1.],
            [6., 5., 4., 3., 2., 1.],
            [6., 5., 4., 3., 2., 1.],
        ]
    ])

    targets = torch.tensor([
        [0, 4, 5]
    ])

    tracker = MetricsTracker()

    tracker.update(logits, targets)

    result = tracker.compute()

    assert result["accuracy"] == pytest.approx(1 / 3)

    assert result["top5_accuracy"] == pytest.approx(2 / 3)

    assert result["total_tokens"] == 3


def test_top5_ignores_masked_tokens():

    logits = torch.randn(1, 4, 10)

    targets = torch.tensor([
        [0, -100, 2, -100]
    ])

    tracker = MetricsTracker()

    tracker.update(logits, targets)

    result = tracker.compute()

    assert result["total_tokens"] == 2

    assert (
        result["top5_accuracy"]
        >= result["accuracy"]
    )


def test_metrics_accumulate_correctly():

    tracker = MetricsTracker()

    logits = torch.tensor([
        [[5., 4., 3., 2., 1., 0.]]
    ])

    tracker.update(
        logits,
        torch.tensor([[0]]),
    )

    tracker.update(
        logits,
        torch.tensor([[5]]),
    )

    result = tracker.compute()

    assert result["total_tokens"] == 2

    assert result["correct_tokens"] == 1

    assert result["correct_top5_tokens"] == 1

    assert result["accuracy"] == pytest.approx(0.5)

    assert result["top5_accuracy"] == pytest.approx(0.5)
