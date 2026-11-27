
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from datasets import load_from_disk
from transformers import AutoTokenizer

from src.data.preprocessing import (
    tokenize_split,
    create_sequences,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.seed import set_seed


def file_sha256(path):
    sha = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha.update(chunk)

    return sha.hexdigest()


def main():
    config_path = PROJECT_ROOT / "configs/data.yaml"

    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    set_seed(config["training"]["seed"])

    raw_path = (
        PROJECT_ROOT / config["dataset"]["raw_path"]
    )

    output_path = (
        PROJECT_ROOT
        / config["dataset"]["processed_path"]
    )

    tokenizer_path = (
        PROJECT_ROOT / config["tokenizer"]["path"]
    )

    output_path.mkdir(parents=True, exist_ok=True)

    dataset = load_from_disk(str(raw_path))

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        local_files_only=True,
    )

    metadata_path = (
        PROJECT_ROOT
        / config["dataset"]["metadata_path"]
    )

    with open(metadata_path, encoding="utf-8") as file:
        source_metadata = json.load(file)

    prep = config["preprocessing"]

    stats = {
        "dataset": source_metadata,
        "tokenizer": config["tokenizer"]["path"],
        "vocab_size": len(tokenizer),
        "tokenizer_sha256": file_sha256(
            tokenizer_path / "tokenizer.json"
        ),
        "seed": config["training"]["seed"],
        "preprocessing": prep,
        "splits": {},
    }

    expected_splits = config["dataset"]["splits"]

    if set(dataset.keys()) != set(expected_splits):
        raise ValueError("Unexpected dataset splits!")

    for split, expected_rows in expected_splits.items():
        print(f"\nProcessing {split}...")

        actual_rows = len(dataset[split])

        if actual_rows != expected_rows:
            raise ValueError(
                f"Split mismatch: {split}. "
                f"Expected {expected_rows}, "
                f"got {actual_rows}"
            )

        token_ids = tokenize_split(
            dataset[split],
            tokenizer,
        )

        sequences = create_sequences(
            token_ids,
            sequence_length=prep["sequence_length"],
            max_prediction_offset=prep[
                "max_prediction_offset"
            ],
            stride=prep["stride"],
        )

        if len(sequences) == 0:
            raise ValueError(
                f"No sequences created for {split}"
            )

        save_path = output_path / f"{split}.npy"

        np.save(save_path, sequences)

        covered_tokens = (
            (len(sequences) - 1) * prep["stride"]
            + sequences.shape[1]
        )

        stats["splits"][split] = {
            "raw_rows": actual_rows,
            "total_tokens": int(len(token_ids)),
            "num_sequences": int(len(sequences)),
            "sequence_shape": list(sequences.shape),
            "discarded_tail_tokens": int(
                len(token_ids) - covered_tokens
            ),
            "sha256": file_sha256(save_path),
        }

        print("Raw rows:", actual_rows)
        print("Total tokens:", len(token_ids))
        print("Sequences:", len(sequences))
        print("Shape:", sequences.shape)
        print("Saved to:", save_path)

    stats_path = output_path / "preprocessing_stats.json"

    with open(stats_path, "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=4)

    print("\nPreprocessing completed successfully!")
    print("Statistics saved to:", stats_path)


if __name__ == "__main__":
    main()
