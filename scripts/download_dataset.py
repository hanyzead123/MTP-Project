
from pathlib import Path
from datetime import datetime, timezone
from datasets import load_dataset
import datasets
import json

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "data" / "raw" / "wikitext2"
METADATA_PATH = ROOT / "configs" / "dataset_metadata.json"

# Dataset configuration
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"

# Get the exact dataset revision
revision = "b08601e04326c79dfdd32d625aee71d232d685c3"

print("Dataset:", DATASET_ID)
print("Configuration:", DATASET_CONFIG)
print("Revision:", revision)

# Download the exact revision
dataset = load_dataset(
    DATASET_ID,
    DATASET_CONFIG,
    revision=revision,
)

# Save dataset locally
DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

dataset.save_to_disk(str(DATASET_PATH))

# Record dataset metadata
metadata = {
    "dataset_name": "WikiText-2",
    "dataset_id": DATASET_ID,
    "configuration": DATASET_CONFIG,
    "revision": revision,
    "source": "https://huggingface.co/datasets/Salesforce/wikitext",
    "download_date": datetime.now(timezone.utc).isoformat(),
    "datasets_library_version": datasets.__version__,
    "language": "English",
    "split_policy": "official",
    "splits": {
        name: len(split)
        for name, split in dataset.items()
    },
    "local_path": "data/raw/wikitext2",
    "tokenizer": "openai-community/gpt2",
    "preprocessing": "none",
}

METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(METADATA_PATH, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("\nDataset downloaded successfully!")
print(dataset)

print("\nDataset location:", DATASET_PATH)
print("Metadata saved to:", METADATA_PATH)

print("\nSample text:")

for sample in dataset["train"]:
    if len(sample["text"].strip()) > 100:
        print(sample["text"][:500])
        break
