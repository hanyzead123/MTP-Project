import json
from pathlib import Path

import torch
import yaml

from transformers import AutoTokenizer

from src.models.factory import build_model

from bonus.kv_cache import greedy_generate


ROOT = Path(__file__).resolve().parents[1]


def main():

    config_path = (
        ROOT
        / "configs/phase2/full_epoch/base_ntp.yaml"
    )

    checkpoint_path = (
        ROOT
        / "checkpoints/phase2/full_epoch/"
        / "base_ntp/seed_42/full/epoch_1.pt"
    )

    with open(
        config_path,
        encoding="utf-8",
    ) as f:

        config = yaml.safe_load(f)

    wrapper = build_model(config)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    wrapper.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    del checkpoint

    wrapper = wrapper.cuda().eval()

    model = wrapper.model

    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "pretrained/gpt2-small",
        local_files_only=True,
    )

    prompt = (
        "Artificial intelligence and machine learning "
        "have become important areas of modern research. "
        "Language models learn statistical relationships "
        "between words and tokens in large collections "
        "of text. "
    ) * 8

    input_ids = tokenizer(
        prompt,
        return_tensors="pt",
    )["input_ids"][:, :128].cuda()

    assert input_ids.size(1) == 128

    print("GPU:", torch.cuda.get_device_name(0))

    print("Prompt length:", input_ids.size(1))

    print("Generated tokens: 64")

    results = {}

    for precision in ["fp32", "bf16"]:

        use_bf16 = precision == "bf16"

        print("\n" + "=" * 70)

        print("PRECISION:", precision.upper())

        print("=" * 70)

        # Warm up both methods.
        for use_cache in [False, True]:

            greedy_generate(
                model,
                input_ids,
                max_new_tokens=64,
                use_cache=use_cache,
                use_bf16=use_bf16,
            )

        uncached = greedy_generate(
            model,
            input_ids,
            max_new_tokens=64,
            use_cache=False,
            use_bf16=use_bf16,
        )

        cached = greedy_generate(
            model,
            input_ids,
            max_new_tokens=64,
            use_cache=True,
            use_bf16=use_bf16,
        )

        uncached_metrics = uncached["metrics"]

        cached_metrics = cached["metrics"]

        speedup = (
            uncached_metrics["total_time_seconds"]
            / cached_metrics["total_time_seconds"]
        )

        agreement = (
            uncached["new_tokens"]
            == cached["new_tokens"]
        ).float().mean().item()

        exact_match = torch.equal(
            uncached["new_tokens"],
            cached["new_tokens"],
        )

        position_reduction = (
            1
            - cached_metrics["processed_token_positions"]
            / uncached_metrics["processed_token_positions"]
        ) * 100

        print("\nWITHOUT KV CACHE")

        print(json.dumps(
            uncached_metrics,
            indent=4,
        ))

        print("\nWITH KV CACHE")

        print(json.dumps(
            cached_metrics,
            indent=4,
        ))

        print("\nCOMPARISON")

        print(f"Speedup: {speedup:.4f}x")

        print(
            f"Token agreement: {agreement:.2%}"
        )

        print("Exact match:", exact_match)

        print(
            f"Processed positions reduction: "
            f"{position_reduction:.4f}%"
        )

        print("\nUNCACHED GENERATION")

        uncached_text = tokenizer.decode(
            uncached["new_tokens"][0].tolist()
        )

        print(uncached_text)

        print("\nCACHED GENERATION")

        cached_text = tokenizer.decode(
            cached["new_tokens"][0].tolist()
        )

        print(cached_text)

        results[precision] = {
            "uncached": uncached_metrics,

            "cached": cached_metrics,

            "speedup": speedup,

            "token_agreement": agreement,

            "exact_match": exact_match,

            "position_reduction_percent":
                position_reduction,

            "uncached_text": uncached_text,

            "cached_text": cached_text,
        }

    output = (
        ROOT
        / "bonus/results/smoke_test.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
        )

    print("\nResults saved:", output)

    print("BONUS SMOKE TEST COMPLETED")


if __name__ == "__main__":

    main()
