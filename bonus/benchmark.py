import argparse
import csv
import gc
import json
import statistics
from pathlib import Path

import torch
import yaml
import transformers

from transformers import AutoTokenizer

from src.models.factory import build_model
from bonus.kv_cache import greedy_generate


ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "base_ntp": {
        "label": "Base NTP",
        "config":
            "configs/phase2/full_epoch/base_ntp.yaml",
        "checkpoint":
            "checkpoints/phase2/full_epoch/"
            "base_ntp/seed_42/full/epoch_1.pt",
    },

    "standard_mtp": {
        "label": "Standard MTP",
        "config":
            "configs/phase2/full_epoch/standard_mtp.yaml",
        "checkpoint":
            "checkpoints/phase2/full_epoch/"
            "standard_mtp/seed_42/full/epoch_1.pt",
    },

    "sp_mtp": {
        "label": "SP-MTP",
        "config":
            "configs/phase2/full_epoch/sp_mtp_001.yaml",
        "checkpoint":
            "checkpoints/phase2/full_epoch/"
            "sp_mtp_001/seed_42/full/epoch_1.pt",
    },

    "gn_sp_mtp": {
        "label": "GN-SP-MTP",
        "config":
            "configs/phase2/adaptive/full_gn_sp_mtp_001.yaml",
        "checkpoint":
            "checkpoints/phase2/adaptive_full/"
            "gn_sp_mtp_001/seed_42/full/epoch_1.pt",
    },
}


METRICS = [
    "total_time_seconds",
    "time_to_first_token_seconds",
    "decode_time_seconds",
    "tokens_per_second",
    "decode_tokens_per_second",
    "peak_allocated_mib",
    "additional_peak_allocated_mib",
    "processed_token_positions",
]


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        default=list(MODELS),
    )

    parser.add_argument(
        "--prompt-lengths",
        nargs="+",
        type=int,
        default=[32, 128, 256, 512, 768],
    )

    parser.add_argument(
        "--generation-lengths",
        nargs="+",
        type=int,
        default=[32, 64, 128],
    )

    parser.add_argument(
        "--warmups",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--output",
        default="bonus/results/final_benchmark",
    )

    return parser.parse_args()


def load_model(name):

    spec = MODELS[name]

    config_path = ROOT / spec["config"]

    checkpoint_path = ROOT / spec["checkpoint"]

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

    global_step = checkpoint["global_step"]

    assert global_step == 1174

    del checkpoint

    total_parameters = sum(
        p.numel()
        for p in wrapper.parameters()
    )

    # Use only the primary next-token predictor.
    model = wrapper.model.to(
        device="cuda",
        dtype=torch.float32,
    ).eval()

    inference_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    del wrapper

    metadata = {
        "checkpoint": spec["checkpoint"],
        "checkpoint_seed": 42,
        "global_step": global_step,
        "training_model_parameters":
            total_parameters,
        "inference_model_parameters":
            inference_parameters,
    }

    return model, metadata


def build_prompt(tokenizer, length):

    text = (
        "Modern computer science explores methods "
        "for solving complex problems efficiently. "
        "Language models process text and learn "
        "relationships between words. "
        "Researchers use controlled experiments "
        "to evaluate model performance. "
        "Memory consumption and inference latency "
        "are important considerations when "
        "deploying neural networks. "
    ) * 50

    prompt = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=length,
    )["input_ids"].cuda()

    assert prompt.shape == (1, length)

    return prompt


def generate(model, prompt, new_tokens, use_cache):

    return greedy_generate(
        model=model,
        input_ids=prompt,
        max_new_tokens=new_tokens,
        use_cache=use_cache,
        use_bf16=False,
    )


def sample_std(values):

    return (
        statistics.stdev(values)
        if len(values) > 1
        else 0.0
    )


def summarize_pairs(rows):

    first = rows[0]

    summary = {
        "model": first["model"],
        "precision": "fp32",
        "prompt_tokens": first["prompt_tokens"],
        "generated_tokens": first["generated_tokens"],
        "repeats": len(rows),
        "mean_token_agreement":
            statistics.mean(
                r["token_agreement"] for r in rows
            ),
        "exact_match_count":
            sum(r["exact_match"] for r in rows),
        "cache_faster_count":
            sum(r["speedup"] > 1 for r in rows),
    }

    for metric in METRICS:

        for mode in ["uncached", "cached"]:

            key = f"{mode}_{metric}"

            values = [
                row[key]
                for row in rows
            ]

            summary[f"{key}_mean"] = (
                statistics.mean(values)
            )

            summary[f"{key}_std"] = (
                sample_std(values)
            )

    speedups = [
        row["speedup"]
        for row in rows
    ]

    summary["mean_speedup"] = (
        statistics.mean(speedups)
    )

    summary["std_speedup"] = (
        sample_std(speedups)
    )

    summary["median_speedup"] = (
        statistics.median(speedups)
    )

    uncached_time = summary[
        "uncached_total_time_seconds_mean"
    ]

    cached_time = summary[
        "cached_total_time_seconds_mean"
    ]

    summary["ratio_of_mean_times"] = (
        uncached_time / cached_time
    )

    summary["latency_reduction_percent"] = (
        100 * (1 - cached_time / uncached_time)
    )

    summary["position_reduction_percent"] = (
        100 * (
            1 - summary[
                "cached_processed_token_positions_mean"
            ]
            / summary[
                "uncached_processed_token_positions_mean"
            ]
        )
    )

    summary["peak_memory_change_mib"] = (
        summary["cached_peak_allocated_mib_mean"]
        - summary["uncached_peak_allocated_mib_mean"]
    )

    return summary


def save_results(output, rows, summaries, metadata):

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename, records in [
        ("benchmark_runs.csv", rows),
        ("benchmark_summary.csv", summaries),
    ]:

        if not records:
            continue

        with open(
            output / filename,
            "w",
            encoding="utf-8",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(records[0].keys()),
            )

            writer.writeheader()

            writer.writerows(records)

    with open(
        output / "benchmark_results.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump({
            "metadata": metadata,
            "runs": rows,
            "summary": summaries,
        }, f, indent=4)


def main():

    args = parse_args()

    if args.repeats < 1:
        raise ValueError("Repeats must be positive")

    if args.warmups < 0:
        raise ValueError("Warmups cannot be negative")

    if any(
        n < 1
        for n in (
            args.prompt_lengths
            + args.generation_lengths
        )
    ):
        raise ValueError("Lengths must be positive")

    if (
        max(args.prompt_lengths)
        + max(args.generation_lengths)
        > 1024
    ):
        raise ValueError(
            "GPT-2 context limit exceeded"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    output = ROOT / args.output

    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "pretrained/gpt2-small",
        local_files_only=True,
    )

    all_rows = []

    summaries = []

    metadata = {
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "precision": "fp32",
        "tf32_matmul_allowed":
            torch.backends.cuda.matmul.allow_tf32,
        "batch_size": 1,
        "decoding": "fixed-length greedy",
        "logits_to_keep": 1,
        "prompt_lengths": args.prompt_lengths,
        "generation_lengths":
            args.generation_lengths,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "models": {},
        "completed": False,
    }

    expected_configurations = (
        len(args.models)
        * len(args.prompt_lengths)
        * len(args.generation_lengths)
    )

    print("GPU:", metadata["gpu"])

    print(
        "Expected configurations:",
        expected_configurations,
    )

    for model_name in args.models:

        print("\n" + "=" * 80)

        print("MODEL:", MODELS[model_name]["label"])

        print("=" * 80)

        model, model_metadata = load_model(
            model_name
        )

        metadata["models"][model_name] = (
            model_metadata
        )

        for prompt_length in args.prompt_lengths:

            prompt = build_prompt(
                tokenizer,
                prompt_length,
            )

            for new_tokens in args.generation_lengths:

                print(
                    f"\nPrompt: {prompt_length} | "
                    f"Generated: {new_tokens}"
                )

                for _ in range(args.warmups):

                    for use_cache in [False, True]:

                        generate(
                            model,
                            prompt,
                            new_tokens,
                            use_cache,
                        )

                pair_rows = []

                for repeat in range(args.repeats):

                    order = (
                        [False, True]
                        if repeat % 2 == 0
                        else [True, False]
                    )

                    pair = {}

                    for use_cache in order:

                        result = generate(
                            model,
                            prompt,
                            new_tokens,
                            use_cache,
                        )

                        pair[use_cache] = {
                            "metrics": result["metrics"],
                            "new_tokens":
                                result["new_tokens"].cpu(),
                        }

                        del result

                    uncached = pair[False]
                    cached = pair[True]

                    a = uncached["new_tokens"]
                    b = cached["new_tokens"]

                    mismatches = (
                        a != b
                    ).nonzero(as_tuple=False)

                    agreement = (
                        (a == b).float().mean().item()
                    )

                    exact_match = torch.equal(a, b)

                    row = {
                        "model": model_name,
                        "precision": "fp32",
                        "prompt_tokens": prompt_length,
                        "generated_tokens": new_tokens,
                        "repeat": repeat + 1,
                        "cached_first": order[0],
                        "token_agreement": agreement,
                        "exact_match": exact_match,
                        "first_mismatch_index": (
                            int(mismatches[0, 1].item())
                            if mismatches.numel()
                            else None
                        ),
                    }

                    for mode, result in [
                        ("uncached", uncached),
                        ("cached", cached),
                    ]:

                        for metric in METRICS:

                            row[f"{mode}_{metric}"] = (
                                result["metrics"][metric]
                            )

                    expected_uncached = (
                        new_tokens * prompt_length
                        + new_tokens * (new_tokens - 1) // 2
                    )

                    expected_cached = (
                        prompt_length + new_tokens - 1
                    )

                    assert (
                        uncached["metrics"][
                            "processed_token_positions"
                        ] == expected_uncached
                    )

                    assert (
                        cached["metrics"][
                            "processed_token_positions"
                        ] == expected_cached
                    )

                    assert (
                        cached["metrics"]["final_cache_length"]
                        == expected_cached
                    )

                    assert (
                        uncached["metrics"]["forward_calls"]
                        == new_tokens
                    )

                    assert (
                        cached["metrics"]["forward_calls"]
                        == new_tokens
                    )

                    row["speedup"] = (
                        row["uncached_total_time_seconds"]
                        / row["cached_total_time_seconds"]
                    )

                    pair_rows.append(row)

                    all_rows.append(row)

                    print(
                        f"  Repeat {repeat + 1}: "
                        f"{row['speedup']:.4f}x | "
                        f"Agreement: {agreement:.2%}"
                    )

                    del pair, uncached, cached

                summary = summarize_pairs(pair_rows)

                summaries.append(summary)

                print(
                    f"  Median speedup: "
                    f"{summary['median_speedup']:.4f}x"
                )

                print(
                    f"  Exact matches: "
                    f"{summary['exact_match_count']}"
                    f"/{args.repeats}"
                )

                print(
                    f"  Progress: "
                    f"{len(summaries)}"
                    f"/{expected_configurations}"
                )

                save_results(
                    output,
                    all_rows,
                    summaries,
                    metadata,
                )

            del prompt

        del model

        gc.collect()

        torch.cuda.empty_cache()

    assert len(summaries) == expected_configurations

    assert len(all_rows) == (
        expected_configurations * args.repeats
    )

    metadata["completed"] = True

    save_results(
        output,
        all_rows,
        summaries,
        metadata,
    )

    print("\n" + "=" * 80)
    print("FINAL BONUS BENCHMARK COMPLETED")
    print("=" * 80)

    print("Configurations:", len(summaries))

    print("Measured pairs:", len(all_rows))

    print(
        "Exact sequence matches:",
        sum(r["exact_match"] for r in all_rows),
        "/",
        len(all_rows),
    )

    print(
        "Mean token agreement:",
        statistics.mean(
            r["token_agreement"]
            for r in all_rows
        ),
    )

    print("\nRESULTS BY MODEL")

    for name in args.models:

        rows = [
            r for r in summaries
            if r["model"] == name
        ]

        best = max(
            rows,
            key=lambda r: r["median_speedup"],
        )

        faster = sum(
            r["median_speedup"] > 1
            for r in rows
        )

        print(
            f"\n{MODELS[name]['label']}"
        )

        print(
            "  Faster configurations:",
            faster,
            "/",
            len(rows),
        )

        print(
            f"  Maximum median speedup: "
            f"{best['median_speedup']:.4f}x"
        )

        print(
            f"  Best workload: "
            f"prompt={best['prompt_tokens']}, "
            f"generation={best['generated_tokens']}"
        )

    print("\nResults saved:", output)


if __name__ == "__main__":
    main()
