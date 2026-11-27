
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader


class LanguageModelingDataset(Dataset):

    def __init__(
        self,
        file_path,
        sequence_length=128,
        num_heads=2,
    ):
        self.file_path = Path(file_path)

        self.sequence_length = sequence_length
        self.num_heads = num_heads

        self.sequences = np.load(
            self.file_path,
            mmap_mode="r",
        )

        required_length = (
            self.sequence_length + self.num_heads
        )

        if self.num_heads < 1:
            raise ValueError("At least one head is required")

        if self.sequences.ndim != 2:
            raise ValueError("Expected a 2D sequence array")

        if self.sequences.shape[1] < required_length:
            raise ValueError(
                "Stored sequences are too short"
            )

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):

        sequence = torch.tensor(
            self.sequences[index],
            dtype=torch.long,
        )

        input_ids = sequence[
            :self.sequence_length
        ]

        targets = torch.stack([
            sequence[
                offset:offset + self.sequence_length
            ]
            for offset in range(
                1, self.num_heads + 1
            )
        ])

        attention_mask = torch.ones_like(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "targets": targets,
        }


def create_dataloader(
    dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0,
    seed=42,
):
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        drop_last=False,
    )
