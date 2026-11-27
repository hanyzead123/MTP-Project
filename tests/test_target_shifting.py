
import numpy as np
import torch

from src.data.dataset import LanguageModelingDataset
from src.data.preprocessing import create_sequences


def test_two_head_target_shifting(tmp_path):

    sequences = np.array(
        [[10, 20, 30, 40, 50, 60]],
        dtype=np.int32,
    )

    path = tmp_path / "sample.npy"

    np.save(path, sequences)

    dataset = LanguageModelingDataset(
        path,
        sequence_length=4,
        num_heads=2,
    )

    sample = dataset[0]

    assert torch.equal(
        sample["input_ids"],
        torch.tensor([10, 20, 30, 40]),
    )

    assert torch.equal(
        sample["targets"][0],
        torch.tensor([20, 30, 40, 50]),
    )

    assert torch.equal(
        sample["targets"][1],
        torch.tensor([30, 40, 50, 60]),
    )

    assert sample["targets"].shape == (2, 4)


def test_sequence_preparation():

    tokens = np.arange(
        1, 15,
        dtype=np.int32,
    )

    sequences = create_sequences(
        tokens,
        sequence_length=4,
        max_prediction_offset=2,
        stride=4,
    )

    expected = np.array([
        [1, 2, 3, 4, 5, 6],
        [5, 6, 7, 8, 9, 10],
        [9, 10, 11, 12, 13, 14],
    ])

    assert np.array_equal(
        sequences,
        expected,
    )


def test_incomplete_sequence_is_dropped():

    tokens = np.arange(
        1, 6,
        dtype=np.int32,
    )

    sequences = create_sequences(
        tokens,
        sequence_length=4,
        max_prediction_offset=2,
        stride=4,
    )

    assert sequences.shape == (0, 6)
