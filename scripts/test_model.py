
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "pretrained" / "gpt2-small"

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available!")

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
).to(device)

model.eval()

print("Model loaded successfully!")
print(f"Parameters: {model.num_parameters():,}")
print("Hidden size:", model.config.n_embd)
print("Vocabulary size:", model.config.vocab_size)
print("Transformer layers:", model.config.n_layer)

prompt = "Artificial intelligence is"

inputs = tokenizer(
    prompt,
    return_tensors="pt",
).to(device)

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=30,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=False,
    )

print("\nGenerated text:")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

print(
    "\nPeak GPU Memory:",
    round(torch.cuda.max_memory_allocated() / 1024**2, 2),
    "MB",
)
