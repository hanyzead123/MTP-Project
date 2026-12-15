import csv
import gc
import json
import statistics
from pathlib import Path

import torch
import yaml

from transformers import AutoTokenizer

from src.models.factory import build_model
from bonus.kv_cache import greedy_generate


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "bonus/results/diagnostics"

PROMPT_LENGTHS = [32, 128, 256, 512, 768]

NEW_TOKENS = 128

WARMUPS = 2

REPEATS = 5

PRECISIONS = [
    "fp32",
    "bf16_autocast",
    "bf16_native",
]


def load_model(precision):

    config_path = (
        ROOT
        / "configs/phase2/full_epoch/base_ntp.yaml"
    )

    checkpoint_path = (
        ROOT
        / "checkpoints/phase2/full_epoch/"
        / "base_ntp/seed_42/full/epoch_1.pt"
    )

    with open(config_path, encoding="utf-8") as f:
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

    dtype = (
        torch.bfloat16
        if precision == "bf16_native"
        else torch.float32
    )

    model = wrapper.model.to(
        device="cuda",
        dtype=dtype,
    ).eval()

    return model


def build_prompt(tokenizer, length):

    text = (
        "Artificial intelligence and machine learning "
        "are important areas of computer science. "
        "Language models learn patterns and statistical "
        "relationships from large collections of text. "
        "Researchers evaluate these models using several "
        "different metrics and experimental methods. "
        "Efficient inference reduces computational cost "
        "while preserving the quality of predictions. "
    ) * 40

    ids = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=length,
    )["input_ids"].cuda()

    assert ids.size(1) == length

    return ids


def run_generation(
    model,
    prompt,
    precision,
    use_cache,
):

    result = greedy_generate(
        model=model,
        input_ids=prompt,
        max_new_tokens=NEW_TOKENS,
        use_cache=use_cache,
        use_bf16=(precision == "bf16_autocast"),
    )

    result["metrics"]["precision"] = precision

    return result


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "pretrained/gpt2-small",
        local_files_only=True,
    )

    all_rows = []

    summaries = []

    print("GPU:", torch.cuda.get_device_name(0))

    for precision in PRECISIONS:

        print("\n" + "=" * 75)
        print("PRECISION:", precision)
        print("=" * 75)

        model = load_model(precision)

        print(
            "Model weight dtype:",
            next(model.parameters()).dtype,
        )

        for length in PROMPT_LENGTHS:

            prompt = build_prompt(
                tokenizer,
                length,
            )

            print(
                f"\nPrompt: {length} | "
                f"Generated: {NEW_TOKENS}"
            )

            # Warm up both modes.
            for repeat in range(WARMUPS):

                for use_cache in [False, True]:

                    run_generation(
                        model,
                        prompt,
                        precision,
                        use_cache,
                    )

            pair_rows = []

            for repeat in range(REPEATS):

                # Alternate execution order.
                order = (
                    [False, True]
                    if repeat % 2 == 0
                    else [True, False]
                )

                pair = {}

                for use_cache in order:

                    result = run_generation(
                        model,
                        prompt,
                        precision,
                        use_cache,
                    )

                    pair[use_cache] = result

                uncached = pair[False]
                cached = pair[True]

                uncached_time = uncached[
                    "metrics"
                ]["total_time_seconds"]

                cached_time = cached[
                    "metrics"
                ]["total_time_seconds"]

                agreement = (
                    uncached["new_tokens"]
                    == cached["new_tokens"]
                ).float().mean().item()

                exact_match = torch.equal(
                    uncached["new_tokens"],
                    cached["new_tokens"],
                )

                mismatch_positions = (
                    uncached["new_tokens"]
                    != cached["new_tokens"]
                ).nonzero(as_tuple=False)

                first_mismatch = (
                    int(mismatch_positions[0, 1].item())
                    if mismatch_positions.numel()
                    else None
                )

                speedup = (
                    uncached_time / cached_time
                )

                row = {
                    "precision": precision,
                    "prompt_tokens": length,
                    "generated_tokens": NEW_TOKENS,
                    "repeat": repeat + 1,
                    "cached_first": order[0],
                    "uncached_seconds": uncached_time,
                    "cached_seconds": cached_time,
                    "speedup": speedup,
                    "token_agreement": agreement,
                    "exact_match": exact_match,
                    "first_mismatch_index": first_mismatch,
                    "uncached_tokens_per_second":
                        uncached["metrics"][
                            "tokens_per_second"
                        ],
                    "cached_tokens_per_second":
                        cached["metrics"][
                            "tokens_per_second"
                        ],
                    "uncached_peak_memory_mib":
                        uncached["metrics"][
                            "peak_allocated_mib"
                        ],
                    "cached_peak_memory_mib":
                        cached["metrics"][
                            "peak_allocated_mib"
                        ],
                    "uncached_ttft_seconds":
                        uncached["metrics"][
                            "time_to_first_token_seconds"
                        ],
                    "cached_ttft_seconds":
                        cached["metrics"][
                            "time_to_first_token_seconds"
                        ],
                    "uncached_processed_positions":
                        uncached["metrics"][
                            "processed_token_positions"
                        ],
                    "cached_processed_positions":
                        cached["metrics"][
                            "processed_token_positions"
                        ],
                }

                pair_rows.append(row)

                all_rows.append(row)

                print(
                    f"  Repeat {repeat + 1}: "
                    f"{speedup:.4f}x | "
                    f"Agreement: {agreement:.2%}"
                )

                del pair, uncached, cached, result

            uncached_times = [
                r["uncached_seconds"]
                for r in pair_rows
            ]

            cached_times = [
                r["cached_seconds"]
                for r in pair_rows
            ]

            speedups = [
                r["speedup"]
                for r in pair_rows
            ]

            summary = {
                "precision": precision,
                "prompt_tokens": length,
                "generated_tokens": NEW_TOKENS,

                "uncached_mean_seconds":
                    statistics.mean(uncached_times),

                "cached_mean_seconds":
                    statistics.mean(cached_times),

                "uncached_std_seconds":
                    statistics.stdev(uncached_times),

                "cached_std_seconds":
                    statistics.stdev(cached_times),

                "mean_paired_speedup":
                    statistics.mean(speedups),

                "std_paired_speedup":
                    statistics.stdev(speedups),

                "median_speedup":
                    statistics.median(speedups),

                "ratio_of_mean_times":
                    statistics.mean(uncached_times)
                    / statistics.mean(cached_times),

                "mean_token_agreement":
                    statistics.mean(
                        r["token_agreement"]
                        for r in pair_rows
                    ),

                "exact_match_count":
                    sum(
                        r["exact_match"]
                        for r in pair_rows
                    ),

                "repeats": REPEATS,

                "uncached_mean_peak_memory_mib":
                    statistics.mean(
                        r["uncached_peak_memory_mib"]
                        for r in pair_rows
                    ),

                "cached_mean_peak_memory_mib":
                    statistics.mean(
                        r["cached_peak_memory_mib"]
                        for r in pair_rows
                    ),
            }

            summaries.append(summary)

            print(
                f"  Median speedup: "
                f"{summary['median_speedup']:.4f}x"
            )

            print(
                f"  Exact matches: "
                f"{summary['exact_match_count']}"
                f"/{REPEATS}"
            )

            del prompt

        del model

        gc.collect()

        torch.cuda.empty_cache()

    for filename, rows in [
        ("diagnostic_runs.csv", all_rows),
        ("diagnostic_summary.csv", summaries),
    ]:

        with open(
            OUTPUT / filename,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0].keys()),
            )

            writer.writeheader()

            writer.writerows(rows)

    with open(
        OUTPUT / "diagnostic_results.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump({
            "settings": {
                "gpu": torch.cuda.get_device_name(0),
                "prompt_lengths": PROMPT_LENGTHS,
                "new_tokens": NEW_TOKENS,
                "warmups": WARMUPS,
                "repeats": REPEATS,
                "precisions": PRECISIONS,
            },
            "runs": all_rows,
            "summary": summaries,
        }, f, indent=4)

    print("\n" + "=" * 110)
    print("FINAL KV CACHE DIAGNOSTIC RESULTS")
    print("=" * 110)

    print(
        f"{'Precision':18s} "
        f"{'Prompt':>8s} "
        f"{'Uncached(s)':>13s} "
        f"{'Cached(s)':>13s} "
        f"{'Speedup':>10s} "
        f"{'Agreement':>12s} "
        f"{'Matches':>9s}"
    )

    for row in summaries:

        print(
            f"{row['precision']:18s} "
            f"{row['prompt_tokens']:8d} "
            f"{row['uncached_mean_seconds']:13.4f} "
            f"{row['cached_mean_seconds']:13.4f} "
            f"{row['median_speedup']:9.4f}x "
            f"{row['mean_token_agreement']:11.2%} "
            f"{row['exact_match_count']:4d}"
            f"/{REPEATS}"
        )

    print("\nMeasured pairs:", len(all_rows))

    print("Results saved:", OUTPUT)

    print("DIAGNOSTIC COMPLETED")


if __name__ == "__main__":
    main()
