
from pathlib import Path
from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "openai-community/gpt2"
MODEL_DIR = PROJECT_ROOT / "pretrained" / "gpt2-small"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading GPT-2 Small...")

snapshot_download(
    repo_id=MODEL_ID,
    local_dir=str(MODEL_DIR),
    allow_patterns=[
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "README.md",
    ],
)

print("Download completed successfully!")
print(f"Model location: {MODEL_DIR}")
