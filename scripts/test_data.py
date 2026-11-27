
import torch
import yaml

from transformers import AutoTokenizer

from src.data.dataset import (
    LanguageModelingDataset,
    create_dataloader,
)

from src.utils.paths import PROJECT_ROOT


def main():
    with open(
        PROJECT_ROOT / "configs/data.yaml",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    data_path = (
        PROJECT_ROOT
        / config["dataset"]["processed_path"]
    )

    tokenizer = AutoTokenizer.from_pretrained(
        PROJECT_ROOT / config["tokenizer"]["path"],
        local_files_only=True,
    )

    sequence_length = config["preprocessing"][
        "sequence_length"
    ]

    num_heads = config["preprocessing"][
        "max_prediction_offset"
    ]

    for split in ["train", "validation", "test"]:

        dataset = LanguageModelingDataset(
            data_path / f"{split}.npy",
            sequence_length=sequence_length,
            num_heads=num_heads,
        )

        loader = create_dataloader(
            dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=(split == "train"),
            num_workers=config["training"]["num_workers"],
            seed=config["training"]["seed"],
        )

        batch = next(iter(loader))

        inputs = batch["input_ids"]
        targets = batch["targets"]
        mask = batch["attention_mask"]

        print(f"\n--- {split.upper()} ---")
        print("Sequences:", len(dataset))
        print("Batches:", len(loader))

        print("Input shape:", inputs.shape)
        print("Targets shape:", targets.shape)
        print("Mask shape:", mask.shape)

        assert inputs.shape[1] == sequence_length

        assert targets.shape[1:] == (
            num_heads, sequence_length
        )

        assert inputs.dtype == torch.long
        assert targets.dtype == torch.long

        assert inputs.min().item() >= 0
        assert inputs.max().item() < len(tokenizer)

        assert targets.min().item() >= 0
        assert targets.max().item() < len(tokenizer)

        assert torch.all(mask == 1)

        # Verify every target offset against inputs.
        for offset in range(1, num_heads + 1):

            assert torch.equal(
                inputs[:, offset:],
                targets[:, offset - 1, :-offset],
            ), f"Head {offset} shifting is incorrect!"

        # Verify the full targets, including future tokens.
        sample = dataset[0]

        stored = torch.tensor(
            dataset.sequences[0],
            dtype=torch.long,
        )

        for offset in range(1, num_heads + 1):
            assert torch.equal(
                sample["targets"][offset - 1],
                stored[offset:offset + sequence_length],
            )

        print("All split checks passed!")

        if split == "train":
            print("\nDecoded sample:")
            print(tokenizer.decode(inputs[0]))

            print("\nFirst 10 input tokens:")
            print(inputs[0, :10].tolist())

            print("\nHead 1 targets:")
            print(targets[0, 0, :10].tolist())

            if num_heads >= 2:
                print("\nHead 2 targets:")
                print(targets[0, 1, :10].tolist())

    print("\nAll data pipeline tests passed!")


if __name__ == "__main__":
    main()
