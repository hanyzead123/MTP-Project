import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results/metrics/phase2"

REPORT = METRICS / "final_report"

FIGURES = ROOT / "results/figures/phase2/final"

REPORT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


MODELS = [
    "Base NTP",
    "Standard MTP",
    "SP-MTP",
    "GN-SP-MTP",
]

SEEDS = [42, 123, 2026]

COLORS = [
    "#64748B",
    "#D97706",
    "#2563EB",
    "#059669",
]


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
})


def load_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


validation_data = load_json(
    METRICS / "final_candidate_summary.json"
)["multi_seed_results"]

test_data = load_json(
    METRICS / "final_test/test_summary.json"
)


def save_table(df, name):

    df.to_csv(
        REPORT / f"{name}.csv",
        index=False,
    )

    print("Saved table:", name)

    return df


def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:

        fig.savefig(
            FIGURES / f"{name}.{extension}",
            bbox_inches="tight",
        )

    plt.close(fig)

    print("Saved figure:", name)


def summary_table(source, metrics):

    rows = []

    for model in MODELS:

        row = {"model": model}

        for metric in metrics:

            values = source[model]["summary"][metric]

            row[f"{metric}_mean"] = values["mean"]
            row[f"{metric}_std"] = values["std"]

        rows.append(row)

    return pd.DataFrame(rows)


def bar_plot(
    labels,
    values,
    ylabel,
    name,
    errors=None,
    decimals=2,
):

    fig, ax = plt.subplots(figsize=(7, 4.5))

    bars = ax.bar(
        labels,
        values,
        yerr=errors,
        capsize=4 if errors is not None else 0,
        color=COLORS[:len(labels)],
        edgecolor="#334155",
        linewidth=0.5,
    )

    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    ax.bar_label(
        bars,
        fmt=f"%.{decimals}f",
        padding=5,
        fontsize=9,
    )

    ax.margins(y=0.18)

    save_figure(fig, name)


def mean_plot(source, metric, ylabel, name):

    values = [
        source[m]["summary"][metric]["mean"]
        for m in MODELS
    ]

    errors = [
        source[m]["summary"][metric]["std"]
        for m in MODELS
    ]

    bar_plot(
        MODELS,
        values,
        ylabel,
        name,
        errors=errors,
        decimals=4,
    )


def paired_plot(source, name):

    fig, ax = plt.subplots(figsize=(7, 4.5))

    candidates = [
        "Standard MTP",
        "SP-MTP",
        "GN-SP-MTP",
    ]

    for index, candidate in enumerate(candidates):

        differences = []

        for seed in SEEDS:

            baseline = next(
                r["accuracy"]
                for r in source["Base NTP"]["runs"]
                if r["seed"] == seed
            )

            proposed = next(
                r["accuracy"]
                for r in source[candidate]["runs"]
                if r["seed"] == seed
            )

            differences.append(proposed - baseline)

        ax.plot(
            [str(s) for s in SEEDS],
            differences,
            marker="o",
            linewidth=1.8,
            label=candidate,
            color=COLORS[index + 1],
        )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel("Random seed")

    ax.set_ylabel(
        "Accuracy difference vs NTP (pp)"
    )

    ax.grid(alpha=0.2)
    ax.legend()

    save_figure(fig, name)


# --------------------------------------------------
# 1. Main comparison tables
# --------------------------------------------------

validation_table = save_table(
    summary_table(
        validation_data,
        ["accuracy", "loss", "ppl"],
    ),
    "validation_summary",
)

test_table = save_table(
    summary_table(
        test_data,
        [
            "accuracy",
            "top5_accuracy",
            "loss",
            "perplexity",
        ],
    ),
    "test_summary",
)

training_table = save_table(
    summary_table(
        validation_data,
        ["time", "throughput", "memory"],
    ),
    "training_efficiency",
)

evaluation_table = save_table(
    summary_table(
        test_data,
        ["evaluation_time", "throughput", "memory"],
    ),
    "evaluation_efficiency",
)


# --------------------------------------------------
# 2. Architecture comparison
# --------------------------------------------------

architecture = pd.DataFrame([
    {
        "model": "Base NTP",
        "heads": 1,
        "total_parameters": 124439808,
        "auxiliary_parameters": 0,
        "shared_projection": False,
        "adaptive_weighting": False,
    },
    {
        "model": "Standard MTP",
        "heads": 2,
        "total_parameters": 163037184,
        "auxiliary_parameters": 38597376,
        "shared_projection": False,
        "adaptive_weighting": False,
    },
    {
        "model": "SP-MTP",
        "heads": 2,
        "total_parameters": 125029632,
        "auxiliary_parameters": 589824,
        "shared_projection": True,
        "adaptive_weighting": False,
    },
    {
        "model": "GN-SP-MTP",
        "heads": 2,
        "total_parameters": 125029632,
        "auxiliary_parameters": 589824,
        "shared_projection": True,
        "adaptive_weighting": True,
    },
])

standard_params = architecture.loc[
    architecture["model"] == "Standard MTP",
    "total_parameters",
].iloc[0]

architecture["parameter_reduction_vs_standard_pct"] = (
    100
    * (
        standard_params
        - architecture["total_parameters"]
    )
    / standard_params
)

save_table(
    architecture,
    "architecture_comparison",
)


# --------------------------------------------------
# 3. Individual seed results
# --------------------------------------------------

individual_rows = []

for split, source in [
    ("validation", validation_data),
    ("test", test_data),
]:

    for model in MODELS:

        for run in source[model]["runs"]:

            row = dict(run)

            row["model"] = model
            row["split"] = split

            individual_rows.append(row)

save_table(
    pd.DataFrame(individual_rows),
    "individual_seed_results",
)


# --------------------------------------------------
# 4. Paired differences
# --------------------------------------------------

paired_rows = []

for split, source in [
    ("validation", validation_data),
    ("test", test_data),
]:

    for candidate in ["SP-MTP", "GN-SP-MTP"]:

        for baseline in ["Base NTP", "Standard MTP"]:

            differences = []

            for seed in SEEDS:

                candidate_run = next(
                    r for r in source[candidate]["runs"]
                    if r["seed"] == seed
                )

                baseline_run = next(
                    r for r in source[baseline]["runs"]
                    if r["seed"] == seed
                )

                differences.append(
                    candidate_run["accuracy"]
                    - baseline_run["accuracy"]
                )

            paired_rows.append({
                "split": split,
                "candidate": candidate,
                "baseline": baseline,
                "seed_42_difference_pp": differences[0],
                "seed_123_difference_pp": differences[1],
                "seed_2026_difference_pp": differences[2],
                "mean_difference_pp": statistics.mean(
                    differences
                ),
                "std_difference_pp": statistics.stdev(
                    differences
                ),
                "wins": sum(d > 0 for d in differences),
                "ties": sum(d == 0 for d in differences),
                "losses": sum(d < 0 for d in differences),
            })

paired_table = save_table(
    pd.DataFrame(paired_rows),
    "paired_differences",
)


# --------------------------------------------------
# 5. Ablation experiments
# --------------------------------------------------

def extract_run(name, path):

    result = load_json(
        METRICS / path / "results.json"
    )

    h = result["history"][-1]

    val = h["validation"]
    train = h["train"]

    return {
        "experiment": name,
        "seed": result["seed"],
        "accuracy": val["accuracy"] * 100,
        "loss": val["loss"],
        "perplexity": val["perplexity"],
        "optimizer_steps": train["optimizer_steps"],
        "training_tokens": train["input_tokens"],
        "validation_tokens": val["total_tokens"],
        "training_time": train["training_time_seconds"],
        "gpu_memory": train["peak_allocated_mib"],
        "mean_auxiliary_weight": train.get(
            "mean_auxiliary_weight"
        ),
        "mean_gradient_ratio": train.get(
            "mean_weighted_gradient_ratio"
        ),
        "mean_gradient_cosine": train.get(
            "mean_gradient_cosine"
        ),
    }


full_experiments = {
    "Base NTP":
        "full_epoch/base_ntp/seed_42/full",

    "Standard MTP":
        "full_epoch/standard_mtp/seed_42/full",

    "SP-MTP 0.50":
        "full_epoch/sp_mtp_050/seed_42/full",

    "SP-MTP 0.10":
        "full_epoch/sp_mtp_010/seed_42/full",

    "SP-MTP 0.01":
        "full_epoch/sp_mtp_001/seed_42/full",

    "Matched Static":
        "adaptive_full/matched_static/seed_42/full",

    "GN-SP-MTP":
        "adaptive_full/gn_sp_mtp_001/seed_42/full",
}

full_ablation = save_table(
    pd.DataFrame([
        extract_run(name, path)
        for name, path in full_experiments.items()
    ]),
    "full_epoch_ablation",
)


pilot_experiments = {
    "Base NTP":
        "extended_pilot/base_ntp/pilot",

    "Standard MTP":
        "extended_pilot/standard_mtp/pilot",

    "SP-MTP 0.50":
        "extended_pilot/sp_mtp_050/pilot",

    "SP-MTP 0.10":
        "extended_pilot/sp_mtp_010/pilot",

    "SP-MTP 0.01":
        "extended_pilot/sp_mtp_001/pilot",

    "Matched Static":
        "adaptive/matched_static/seed_42/pilot",

    "GN-SP-MTP 0.01":
        "adaptive/gn_sp_mtp_001/seed_42/pilot",

    "GN-SP-MTP 0.05":
        "adaptive/gn_sp_mtp_005/seed_42/pilot",

    "GN-SP-MTP 0.10":
        "adaptive/gn_sp_mtp_010/seed_42/pilot",
}

pilot_ablation = save_table(
    pd.DataFrame([
        extract_run(name, path)
        for name, path in pilot_experiments.items()
    ]),
    "pilot_ablation",
)


# --------------------------------------------------
# 6. Gradient analysis
# --------------------------------------------------

gradient_names = {
    "standard_initial": "Standard Initial",
    "standard_trained": "Standard Trained",
    "shared_initial": "Shared Initial",
    "shared_trained": "Shared Trained",
}

gradient_rows = []

for directory, label in gradient_names.items():

    result = load_json(
        METRICS
        / "gradient_analysis"
        / directory
        / "summary.json"
    )

    result["experiment"] = label

    gradient_rows.append(result)

gradient_table = save_table(
    pd.DataFrame(gradient_rows),
    "gradient_analysis",
)


# --------------------------------------------------
# 7. Adaptive statistics
# --------------------------------------------------

adaptive_rows = []

for run in validation_data["GN-SP-MTP"]["runs"]:

    adaptive_rows.append({
        "seed": run["seed"],
        "target_gradient_ratio": 0.01,
        "actual_gradient_ratio": run["gradient_ratio"],
        "mean_auxiliary_weight": run["mean_weight"],
    })

save_table(
    pd.DataFrame(adaptive_rows),
    "adaptive_statistics",
)


# --------------------------------------------------
# 8. Main figures
# --------------------------------------------------

mean_plot(
    validation_data,
    "accuracy",
    "Validation top-1 accuracy (%)",
    "01_validation_accuracy",
)

mean_plot(
    test_data,
    "accuracy",
    "Test top-1 accuracy (%)",
    "02_test_accuracy",
)

mean_plot(
    test_data,
    "top5_accuracy",
    "Test top-5 accuracy (%)",
    "03_test_top5_accuracy",
)

mean_plot(
    test_data,
    "perplexity",
    "Test perplexity",
    "04_test_perplexity",
)

mean_plot(
    test_data,
    "loss",
    "Test cross-entropy loss",
    "05_test_loss",
)

bar_plot(
    MODELS,
    architecture["total_parameters"] / 1e6,
    "Parameters (millions)",
    "06_parameter_comparison",
)

bar_plot(
    MODELS,
    architecture["auxiliary_parameters"] / 1e6,
    "Auxiliary parameters (millions)",
    "07_auxiliary_parameters",
)

mean_plot(
    validation_data,
    "memory",
    "Peak training memory (MiB)",
    "08_training_gpu_memory",
)

mean_plot(
    validation_data,
    "time",
    "Training time (seconds)",
    "09_training_time",
)

mean_plot(
    validation_data,
    "throughput",
    "Training input tokens per second",
    "10_training_throughput",
)

mean_plot(
    test_data,
    "memory",
    "Peak evaluation memory (MiB)",
    "11_evaluation_gpu_memory",
)

mean_plot(
    test_data,
    "throughput",
    "Evaluation tokens per second",
    "12_evaluation_throughput",
)

paired_plot(
    validation_data,
    "13_paired_validation_accuracy",
)

paired_plot(
    test_data,
    "14_paired_test_accuracy",
)


# --------------------------------------------------
# 9. Static auxiliary weight sensitivity
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

weights = [0.01, 0.10, 0.50]

for source, label, color in [
    (pilot_ablation, "200 steps", COLORS[2]),
    (full_ablation, "Full epoch", COLORS[3]),
]:

    accuracies = [
        source.loc[
            source["experiment"] == f"SP-MTP {w:.2f}",
            "accuracy",
        ].iloc[0]
        for w in weights
    ]

    ax.plot(
        weights,
        accuracies,
        marker="o",
        linewidth=2,
        label=label,
        color=color,
    )

ax.set_xscale("log")
ax.set_xlabel("Static auxiliary loss weight")
ax.set_ylabel("Validation accuracy (%)")
ax.legend()
ax.grid(alpha=0.2)

save_figure(
    fig,
    "15_auxiliary_weight_sensitivity",
)


# --------------------------------------------------
# 10. Gradient alignment figures
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

labels = gradient_table["experiment"]

values = gradient_table["mean_cosine_similarity"]

ax.bar(
    labels,
    values,
    color=[
        COLORS[1],
        COLORS[1],
        COLORS[2],
        COLORS[2],
    ],
)

ax.axhline(0, color="black", linewidth=1)

ax.set_ylabel("Mean gradient cosine similarity")

ax.set_ylim(-1, 1)

ax.tick_params(axis="x", rotation=15)

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "16_gradient_cosine_similarity",
)


fig, ax = plt.subplots(figsize=(7, 4.5))

bars = ax.bar(
    labels,
    gradient_table["conflict_rate_percent"],
    color=[
        COLORS[1],
        COLORS[1],
        COLORS[2],
        COLORS[2],
    ],
)

ax.set_ylabel("Gradient conflict rate (%)")

ax.set_ylim(0, 115)

ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=4,
)

ax.tick_params(axis="x", rotation=15)

ax.grid(axis="y", alpha=0.2)

save_figure(
    fig,
    "17_gradient_conflict_rate",
)


# --------------------------------------------------
# 11. Full-epoch ablation figure
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

rows = full_ablation.sort_values("accuracy")

ax.barh(
    rows["experiment"],
    rows["accuracy"],
    color=[
        COLORS[3] if name == "GN-SP-MTP"
        else COLORS[2] if name.startswith("SP-MTP")
        else COLORS[0]
        for name in rows["experiment"]
    ],
)

ax.set_xlabel("Validation top-1 accuracy (%)")

ax.set_xlim(0, 43)

ax.grid(axis="x", alpha=0.2)

save_figure(
    fig,
    "18_full_epoch_ablation",
)


# --------------------------------------------------
# 12. Adaptive target ratio figure
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

ratios = [0.01, 0.05, 0.10]

accuracies = [
    pilot_ablation.loc[
        pilot_ablation["experiment"]
        == f"GN-SP-MTP {r:.2f}",
        "accuracy",
    ].iloc[0]
    for r in ratios
]

ax.plot(
    ratios,
    accuracies,
    marker="o",
    color=COLORS[3],
    linewidth=2,
)

ax.axhline(
    pilot_ablation.loc[
        pilot_ablation["experiment"] == "Base NTP",
        "accuracy",
    ].iloc[0],
    linestyle="--",
    color=COLORS[0],
    label="Base NTP",
)

ax.set_xlabel("Target hidden-state gradient ratio")
ax.set_ylabel("Validation accuracy (%)")
ax.legend()
ax.grid(alpha=0.2)

save_figure(
    fig,
    "19_adaptive_ratio_sensitivity",
)


# --------------------------------------------------
# 13. Final Markdown report
# --------------------------------------------------

def markdown_table(df):

    columns = list(df.columns)

    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]

    for _, row in df.iterrows():

        values = []

        for value in row:

            if isinstance(value, (float, np.floating)):
                values.append(f"{value:.6f}")

            elif pd.isna(value):
                values.append("-")

            else:
                values.append(str(value))

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


main_rows = []

for model in MODELS:

    row = {
        "Model": model,
    }

    for label, source, metric in [
        (
            "Validation accuracy (%)",
            validation_data,
            "accuracy",
        ),
        (
            "Test accuracy (%)",
            test_data,
            "accuracy",
        ),
        (
            "Test top-5 (%)",
            test_data,
            "top5_accuracy",
        ),
        (
            "Test perplexity",
            test_data,
            "perplexity",
        ),
    ]:

        values = source[model]["summary"][metric]

        row[label] = (
            f"{values['mean']:.6f} "
            f"+/- {values['std']:.6f}"
        )

    main_rows.append(row)


main_table = pd.DataFrame(main_rows)

save_table(main_table, "main_results")


report = [
    "# Phase 2 Final Experimental Results",
    "",
    "## Experimental Setup",
    "",
    "- Backbone: GPT-2 Small",
    "- Dataset: WikiText-2",
    "- Sequence length: 128",
    "- Epochs: 1",
    "- Random seeds: 42, 123, 2026",
    "- Optimizer steps per full run: 1174",
    "- Training tokens per full run: 2403584",
    "- Validation tokens per run: 248448",
    "- Test tokens per run: 284544",
    "- GPU: NVIDIA RTX 4060 Laptop GPU",
    "- Precision: BF16",
    "",
    "## Main Results",
    "",
    markdown_table(main_table),
    "",
    "## Architecture Comparison",
    "",
    markdown_table(architecture),
    "",
    "## Training Efficiency",
    "",
    markdown_table(training_table),
    "",
    "## Evaluation Efficiency",
    "",
    markdown_table(evaluation_table),
    "",
    "## Paired Accuracy Differences",
    "",
    markdown_table(paired_table),
    "",
    "## Full-Epoch Ablations",
    "",
    markdown_table(full_ablation),
    "",
    "## Conclusions",
    "",
    "GN-SP-MTP consistently improves test accuracy "
    "over Standard MTP across all three seeds.",
    "",
    "GN-SP-MTP achieves comparable next-token "
    "predictive quality to Base NTP, but does not "
    "establish statistically reliable superiority.",
    "",
    "Shared projection reduces total parameter "
    "overhead and auxiliary parameter count.",
    "",
    "Adaptive weighting controls hidden-state "
    "gradient magnitude but introduces additional "
    "training overhead.",
    "",
    "The study is limited to GPT-2 Small, WikiText-2, "
    "one training epoch and three random seeds.",
    "",
    "Evaluation throughput includes full model "
    "forward passes and metric computation; it is "
    "not autoregressive generation throughput.",
]

(REPORT / "FINAL_RESULTS.md").write_text(
    "\n".join(report) + "\n",
    encoding="utf-8",
)


# --------------------------------------------------
# Finished
# --------------------------------------------------

print("\n" + "=" * 70)
print("FINAL PHASE 2 REPORT GENERATED")
print("=" * 70)

print("\nMain results:")

print(main_table.to_string(index=False))

print("\nCSV tables:", len(list(REPORT.glob("*.csv"))))

print("PNG figures:", len(list(FIGURES.glob("*.png"))))

print("SVG figures:", len(list(FIGURES.glob("*.svg"))))

print("Report directory:", REPORT)

print("Figures directory:", FIGURES)
