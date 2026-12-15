import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "bonus/results"

REPORT = RESULTS / "final_report"

FIGURES = RESULTS / "figures"

REPORT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


MODELS = {
    "base_ntp": "Base NTP",
    "standard_mtp": "Standard MTP",
    "sp_mtp": "SP-MTP",
    "gn_sp_mtp": "GN-SP-MTP",
}

COLORS = {
    "base_ntp": "#64748B",
    "standard_mtp": "#D97706",
    "sp_mtp": "#2563EB",
    "gn_sp_mtp": "#059669",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
})


with open(
    RESULTS / "final_benchmark/benchmark_results.json",
    encoding="utf-8",
) as f:
    benchmark = json.load(f)


with open(
    RESULTS / "diagnostics/diagnostic_results.json",
    encoding="utf-8",
) as f:
    diagnostics = json.load(f)


metadata = benchmark["metadata"]

runs = pd.DataFrame(benchmark["runs"])

summary = pd.DataFrame(benchmark["summary"])

diagnostic_summary = pd.DataFrame(
    diagnostics["summary"]
)


assert metadata["completed"]

assert len(runs) == 300

assert len(summary) == 60

assert not summary.duplicated([
    "model",
    "prompt_tokens",
    "generated_tokens",
]).any()

assert not runs.duplicated([
    "model",
    "prompt_tokens",
    "generated_tokens",
    "repeat",
]).any()

assert set(summary["model"]) == set(MODELS)

assert set(summary["prompt_tokens"]) == {
    32, 128, 256, 512, 768
}

assert set(summary["generated_tokens"]) == {
    32, 64, 128
}

assert (summary["repeats"] == 5).all()

assert len(diagnostic_summary) == 15


def save_table(df, name):

    df.to_csv(
        REPORT / f"{name}.csv",
        index=False,
    )

    print("Saved table:", name)

    return df


def save_figure(fig, name):

    fig.tight_layout()

    for ext in ["png", "svg"]:

        fig.savefig(
            FIGURES / f"{name}.{ext}",
            bbox_inches="tight",
        )

    plt.close(fig)

    print("Saved figure:", name)


def markdown_table(df):

    columns = list(df.columns)

    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]

    for _, row in df.iterrows():

        cells = []

        for value in row:

            if pd.isna(value):
                cells.append("-")

            elif isinstance(value, (float, np.floating)):
                cells.append(f"{value:.4f}")

            else:
                cells.append(str(value))

        lines.append(
            "| " + " | ".join(cells) + " |"
        )

    return "\n".join(lines)


# -------------------------------------------------
# 1. Model-level summaries
# -------------------------------------------------

model_rows = []

best_rows = []

for model, label in MODELS.items():

    s = summary[
        summary["model"] == model
    ]

    r = runs[
        runs["model"] == model
    ]

    best = s.loc[
        s["median_speedup"].idxmax()
    ]

    model_rows.append({
        "model": label,
        "configurations": len(s),
        "measured_pairs": len(r),
        "faster_configurations": int(
            (s["median_speedup"] > 1).sum()
        ),
        "faster_configurations_percent": (
            100
            * (s["median_speedup"] > 1).mean()
        ),
        "exact_matches": int(
            r["exact_match"].sum()
        ),
        "token_agreement_percent": (
            100 * r["token_agreement"].mean()
        ),
        "maximum_median_speedup":
            best["median_speedup"],
        "best_prompt_tokens":
            int(best["prompt_tokens"]),
        "best_generated_tokens":
            int(best["generated_tokens"]),
        "best_workload_latency_reduction_percent":
            best["latency_reduction_percent"],
    })

    best_row = best.to_dict()

    best_row["model"] = label

    best_rows.append(best_row)


model_summary = save_table(
    pd.DataFrame(model_rows),
    "model_summary",
)

best_workloads = save_table(
    pd.DataFrame(best_rows),
    "best_workloads",
)


# -------------------------------------------------
# 2. Workload summary
# -------------------------------------------------

workload_rows = []

for length, rows in summary.groupby("prompt_tokens"):

    workload_rows.append({
        "prompt_tokens": length,
        "configurations": len(rows),
        "faster_configurations": int(
            (rows["median_speedup"] > 1).sum()
        ),
        "mean_configuration_median_speedup":
            rows["median_speedup"].mean(),
        "minimum_median_speedup":
            rows["median_speedup"].min(),
        "maximum_median_speedup":
            rows["median_speedup"].max(),
        "exact_matches":
            int(rows["exact_match_count"].sum()),
    })


workload_summary = save_table(
    pd.DataFrame(workload_rows),
    "workload_summary",
)


# -------------------------------------------------
# 3. Precision diagnostic comparison
# -------------------------------------------------

save_table(
    diagnostic_summary,
    "precision_comparison",
)


# -------------------------------------------------
# 4. Memory comparison
# -------------------------------------------------

memory_columns = [
    "model",
    "prompt_tokens",
    "generated_tokens",
    "uncached_peak_allocated_mib_mean",
    "cached_peak_allocated_mib_mean",
    "uncached_additional_peak_allocated_mib_mean",
    "cached_additional_peak_allocated_mib_mean",
    "peak_memory_change_mib",
]

memory_table = summary[memory_columns].copy()

memory_table["model"] = (
    memory_table["model"].map(MODELS)
)

save_table(
    memory_table,
    "memory_comparison",
)


# -------------------------------------------------
# 5. Correctness summary
# -------------------------------------------------

correctness = model_summary[[
    "model",
    "measured_pairs",
    "exact_matches",
    "token_agreement_percent",
]].copy()

save_table(
    correctness,
    "correctness_summary",
)


# -------------------------------------------------
# 6. Complete workload metrics
# -------------------------------------------------

save_table(
    summary,
    "all_workload_metrics",
)


# -------------------------------------------------
# 7. Speedup vs prompt length
# -------------------------------------------------

for new_tokens in [32, 64, 128]:

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for model, label in MODELS.items():

        data = summary[
            (summary["model"] == model)
            & (summary["generated_tokens"] == new_tokens)
        ].sort_values("prompt_tokens")

        ax.plot(
            data["prompt_tokens"],
            data["median_speedup"],
            marker="o",
            linewidth=2,
            color=COLORS[model],
            label=label,
        )

    ax.axhline(
        1,
        color="black",
        linestyle="--",
        label="No speedup",
    )

    ax.set_xlabel("Prompt length (tokens)")

    ax.set_ylabel("Median paired speedup (x)")

    ax.set_title(
        f"KV cache speedup: {new_tokens} generated tokens"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    save_figure(
        fig,
        f"speedup_generation_{new_tokens}",
    )


# -------------------------------------------------
# 8. Latency scaling
# -------------------------------------------------

for model, label in MODELS.items():

    data = summary[
        (summary["model"] == model)
        & (summary["generated_tokens"] == 128)
    ].sort_values("prompt_tokens")

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for mode, name in [
        ("uncached", "Without cache"),
        ("cached", "With cache"),
    ]:

        ax.errorbar(
            data["prompt_tokens"],
            data[f"{mode}_total_time_seconds_mean"],
            yerr=data[
                f"{mode}_total_time_seconds_std"
            ],
            marker="o",
            capsize=4,
            linewidth=2,
            label=name,
        )

    ax.set_xlabel("Prompt length (tokens)")

    ax.set_ylabel("Generation latency (seconds)")

    ax.set_title(f"{label}: latency scaling")

    ax.set_ylim(bottom=0)

    ax.legend()

    ax.grid(alpha=0.2)

    save_figure(
        fig,
        f"latency_scaling_{model}",
    )


# -------------------------------------------------
# 9. Speedup heatmaps
# -------------------------------------------------

for model, label in MODELS.items():

    data = summary[
        summary["model"] == model
    ]

    matrix = data.pivot(
        index="prompt_tokens",
        columns="generated_tokens",
        values="median_speedup",
    )

    fig, ax = plt.subplots(figsize=(6, 4.5))

    image = ax.imshow(
        matrix.values,
        aspect="auto",
        cmap="RdYlGn",
        vmin=0.8,
        vmax=4.2,
    )

    ax.set_xticks(
        range(len(matrix.columns)),
        matrix.columns,
    )

    ax.set_yticks(
        range(len(matrix.index)),
        matrix.index,
    )

    for i in range(len(matrix.index)):

        for j in range(len(matrix.columns)):

            ax.text(
                j,
                i,
                f"{matrix.iloc[i, j]:.2f}x",
                ha="center",
                va="center",
            )

    ax.set_xlabel("Generated tokens")

    ax.set_ylabel("Prompt tokens")

    ax.set_title(f"{label}: KV cache speedup")

    fig.colorbar(
        image,
        ax=ax,
        label="Median speedup (x)",
    )

    save_figure(
        fig,
        f"speedup_heatmap_{model}",
    )


# -------------------------------------------------
# 10. Best speedup across models
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

bars = ax.bar(
    model_summary["model"],
    model_summary["maximum_median_speedup"],
    color=list(COLORS.values()),
)

ax.bar_label(
    bars,
    fmt="%.2fx",
    padding=4,
)

ax.axhline(
    1,
    linestyle="--",
    color="black",
)

ax.set_ylabel("Maximum median speedup (x)")

ax.set_ylim(0, 5)

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "maximum_speedup",
)


# -------------------------------------------------
# 11. Latency reduction
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

bars = ax.bar(
    model_summary["model"],
    model_summary[
        "best_workload_latency_reduction_percent"
    ],
    color=list(COLORS.values()),
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4,
)

ax.set_ylabel("Mean latency reduction (%)")

ax.set_ylim(0, 100)

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "best_workload_latency_reduction",
)


# -------------------------------------------------
# 12. Throughput comparison
# -------------------------------------------------

data = summary[
    (summary["prompt_tokens"] == 768)
    & (summary["generated_tokens"] == 128)
].set_index("model").loc[list(MODELS)]

x = np.arange(len(MODELS))

width = 0.35

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.bar(
    x - width / 2,
    data["uncached_tokens_per_second_mean"],
    width,
    yerr=data["uncached_tokens_per_second_std"],
    capsize=3,
    label="Without cache",
)

ax.bar(
    x + width / 2,
    data["cached_tokens_per_second_mean"],
    width,
    yerr=data["cached_tokens_per_second_std"],
    capsize=3,
    label="With cache",
)

ax.set_xticks(
    x,
    list(MODELS.values()),
)

ax.set_ylabel("Generated tokens per second")

ax.legend()

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "long_context_throughput",
)


# -------------------------------------------------
# 13. Peak memory comparison
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.bar(
    x - width / 2,
    data["uncached_peak_allocated_mib_mean"],
    width,
    label="Without cache",
)

ax.bar(
    x + width / 2,
    data["cached_peak_allocated_mib_mean"],
    width,
    label="With cache",
)

ax.set_xticks(
    x,
    list(MODELS.values()),
)

ax.set_ylabel("Peak allocated GPU memory (MiB)")

ax.legend()

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "long_context_gpu_memory",
)


# -------------------------------------------------
# 14. Precision diagnostic speedup
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

for precision, data in diagnostic_summary.groupby(
    "precision"
):

    data = data.sort_values("prompt_tokens")

    ax.plot(
        data["prompt_tokens"],
        data["median_speedup"],
        marker="o",
        linewidth=2,
        label=precision,
    )

ax.axhline(
    1,
    color="black",
    linestyle="--",
)

ax.set_xlabel("Prompt length (tokens)")

ax.set_ylabel("Median paired speedup (x)")

ax.legend()

ax.grid(alpha=0.2)

save_figure(
    fig,
    "precision_diagnostic_speedup",
)


# -------------------------------------------------
# 15. Precision correctness comparison
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

for precision, data in diagnostic_summary.groupby(
    "precision"
):

    data = data.sort_values("prompt_tokens")

    ax.plot(
        data["prompt_tokens"],
        100 * data["mean_token_agreement"],
        marker="o",
        linewidth=2,
        label=precision,
    )

ax.set_xlabel("Prompt length (tokens)")

ax.set_ylabel("Generated-token agreement (%)")

ax.set_ylim(0, 105)

ax.legend()

ax.grid(alpha=0.2)

save_figure(
    fig,
    "precision_diagnostic_correctness",
)


# -------------------------------------------------
# 16. Processed-token positions
# -------------------------------------------------

data = summary[
    (summary["model"] == "gn_sp_mtp")
    & (summary["generated_tokens"] == 128)
].sort_values("prompt_tokens")

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(
    data["prompt_tokens"],
    data["uncached_processed_token_positions_mean"],
    marker="o",
    label="Without cache",
)

ax.plot(
    data["prompt_tokens"],
    data["cached_processed_token_positions_mean"],
    marker="o",
    label="With cache",
)

ax.set_yscale("log")

ax.set_xlabel("Prompt length (tokens)")

ax.set_ylabel(
    "Processed input positions (log scale)"
)

ax.legend()

ax.grid(alpha=0.2)

save_figure(
    fig,
    "processed_token_positions",
)


# -------------------------------------------------
# 17. Final Markdown results
# -------------------------------------------------

best = summary.loc[
    summary["median_speedup"].idxmax()
]

faster_count = int(
    (summary["median_speedup"] > 1).sum()
)

exact_count = int(
    runs["exact_match"].sum()
)

agreement = (
    100 * runs["token_agreement"].mean()
)

report = [
    "# Bonus: KV Cache Inference Optimization",
    "",
    "## Experimental Setup",
    "",
    f"- GPU: {metadata['gpu']}",
    f"- PyTorch: {metadata['pytorch']}",
    f"- Transformers: {metadata['transformers']}",
    "- Precision: FP32",
    "- Checkpoint seed: 42",
    "- Batch size: 1",
    "- Decoding: fixed-length greedy",
    "- Prompt lengths: 32, 128, 256, 512, 768",
    "- Generation lengths: 32, 64, 128",
    "- Warmups per mode: 2",
    "- Measured repetitions per mode: 5",
    "- Additional training: None",
    "",
    "## Main Results",
    "",
    markdown_table(model_summary),
    "",
    "## Workload Dependence",
    "",
    markdown_table(workload_summary),
    "",
    "## Best Observed Workload",
    "",
    f"- Model: {MODELS[best['model']]}",
    f"- Prompt tokens: {int(best['prompt_tokens'])}",
    f"- Generated tokens: {int(best['generated_tokens'])}",
    f"- Median speedup: {best['median_speedup']:.4f}x",
    f"- Mean latency reduction: "
    f"{best['latency_reduction_percent']:.4f}%",
    "",
    "## Correctness",
    "",
    markdown_table(correctness),
    "",
    f"Exact sequence matches: {exact_count}/{len(runs)}.",
    "",
    f"Mean generated-token agreement: {agreement:.2f}%.",
    "",
    "## Conclusions",
    "",
    f"KV caching improved median generation performance "
    f"in {faster_count}/{len(summary)} configurations.",
    "",
    "The strongest benefits occurred for longer prompts.",
    "",
    "Short prompts can experience a slowdown because "
    "cache-management overhead may outweigh savings.",
    "",
    "FP32 was selected after exploratory precision "
    "diagnostics. BF16 experiments showed sequence "
    "divergence for some prompts.",
    "",
    "The optimization uses existing Hugging Face "
    "DynamicCache functionality and does not introduce "
    "a new caching algorithm.",
    "",
    "Only the primary next-token predictor is used.",
    "",
    "## Limitations",
    "",
    "- One GPU and one checkpoint seed per model.",
    "- Synthetic prompts rather than diverse real workloads.",
    "- Five timing repetitions per workload.",
    "- Fixed-length greedy decoding.",
    "- FP32 selection followed exploratory diagnostics.",
    "- Auxiliary MTP decoding is not benchmarked.",
    "- Timing variation can affect cross-model comparisons.",
    "- Results do not guarantee identical outputs for all "
    "possible prompts or precision settings.",
]

(REPORT / "BONUS_RESULTS.md").write_text(
    "\n".join(report) + "\n",
    encoding="utf-8",
)


print("\n" + "=" * 70)

print("FINAL BONUS REPORT GENERATED")

print("=" * 70)

print(model_summary.to_string(index=False))

print("\nCSV tables:", len(list(REPORT.glob("*.csv"))))

print("PNG figures:", len(list(FIGURES.glob("*.png"))))

print("SVG figures:", len(list(FIGURES.glob("*.svg"))))

print("Report directory:", REPORT)

print("Figures directory:", FIGURES)


if __name__ == "__main__":
    pass
