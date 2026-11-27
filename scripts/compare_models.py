
import argparse
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.paths import PROJECT_ROOT


METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def load_results(model_name, mode):

    path = (
        METRICS_DIR
        / model_name
        / mode
        / "results.json"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def extract_metrics(results):

    history = results["history"]

    final_epoch = history[-1]

    validation = final_epoch["validation"]

    initial = results["baseline_validation"]

    training_time = sum(
        epoch["train"]["training_time_seconds"]
        for epoch in history
    )

    input_tokens = sum(
        epoch["train"]["input_tokens"]
        for epoch in history
    )

    optimizer_steps = sum(
        epoch["train"]["optimizer_steps"]
        for epoch in history
    )

    return {
        "model": results["model"],
        "parameters": results["parameters"],
        "trainable_parameters": (
            results["trainable_parameters"]
        ),
        "initial_validation_loss": initial["loss"],
        "validation_loss": validation["loss"],
        "perplexity": validation["perplexity"],
        "accuracy_percent": (
            validation["accuracy"] * 100
        ),
        "training_time_seconds": training_time,
        "throughput_tokens_per_second": (
            input_tokens / training_time
        ),
        "peak_allocated_mib": max(
            epoch["train"]["peak_allocated_mib"]
            for epoch in history
        ),
        "peak_reserved_mib": max(
            epoch["train"]["peak_reserved_mib"]
            for epoch in history
        ),
        "input_tokens": input_tokens,
        "validation_tokens": validation["total_tokens"],
        "optimizer_steps": optimizer_steps,
        "epochs": len(history),
        "seed": results["seed"],
        "gpu": results["gpu"],
    }


def check_budget(df):

    fields = [
        "input_tokens",
        "validation_tokens",
        "optimizer_steps",
        "epochs",
        "seed",
        "gpu",
    ]

    print("\nExperimental budget checks:")

    for field in fields:

        matched = df[field].nunique() == 1

        status = "MATCHED" if matched else "DIFFERENT"

        print(f"{field}: {status}")

    print(
        "\nNote: matched budgets do not guarantee "
        "identical computational costs or data order."
    )


def save_markdown(df, output_path):

    fields = {
        "parameters": "Parameters",
        "initial_validation_loss": (
            "Initial validation loss"
        ),
        "validation_loss": "Validation loss",
        "perplexity": "Perplexity",
        "accuracy_percent": "Top-1 accuracy (%)",
        "training_time_seconds": "Training time (s)",
        "throughput_tokens_per_second": (
            "Throughput (tokens/s)"
        ),
        "peak_allocated_mib": (
            "Peak allocated memory (MiB)"
        ),
        "peak_reserved_mib": (
            "Peak reserved memory (MiB)"
        ),
        "input_tokens": "Training input tokens",
        "validation_tokens": "Validation tokens",
        "optimizer_steps": "Optimizer steps",
        "epochs": "Epochs",
        "seed": "Seed",
    }

    names = df["model"].tolist()

    lines = [
        "# Model Comparison",
        "",
        "| Metric | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
    ]

    for key, label in fields.items():

        values = []

        for value in df[key]:

            if key in [
                "parameters",
                "input_tokens",
                "validation_tokens",
                "optimizer_steps",
                "epochs",
                "seed",
            ]:

                formatted = f"{int(value):,}"

            else:

                formatted = f"{value:.6f}"

            values.append(formatted)

        lines.append(
            f"| {label} | "
            + " | ".join(values)
            + " |"
        )

    output_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def create_plot(df, metric, ylabel, output_dir):

    labels = {
        "base_ntp": "Base NTP",
        "standard_mtp": "Standard MTP",
        "improved_mtp": "Improved MTP",
    }

    names = [
        labels.get(name, name)
        for name in df["model"]
    ]

    fig, ax = plt.subplots(figsize=(6, 4))

    bars = ax.bar(names, df[metric])

    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4,
    )

    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{metric}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output_dir / f"{metric}.svg",
        bbox_inches="tight",
    )

    plt.close(fig)


def relative_comparison(df):

    baseline = df[
        df["model"] == "base_ntp"
    ]

    if baseline.empty:
        return pd.DataFrame()

    baseline = baseline.iloc[0]

    rows = []

    for _, row in df.iterrows():

        if row["model"] == "base_ntp":
            continue

        comparison = {
            "model": row["model"],
        }

        fields = [
            "parameters",
            "validation_loss",
            "perplexity",
            "training_time_seconds",
            "throughput_tokens_per_second",
            "peak_allocated_mib",
            "peak_reserved_mib",
        ]

        for field in fields:

            comparison[f"{field}_change_percent"] = (
                (row[field] - baseline[field])
                / baseline[field]
                * 100
            )

        comparison["accuracy_change_pp"] = (
            row["accuracy_percent"]
            - baseline["accuracy_percent"]
        )

        rows.append(comparison)

    return pd.DataFrame(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "base_ntp",
            "standard_mtp",
        ],
    )

    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="full",
    )

    args = parser.parse_args()

    output_dir = (
        METRICS_DIR / "comparison" / args.mode
    )

    figures_dir = (
        FIGURES_DIR / "comparison" / args.mode
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    for model_name in args.models:

        results = load_results(
            model_name,
            args.mode,
        )

        rows.append(
            extract_metrics(results)
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        output_dir / "comparison.csv",
        index=False,
    )

    save_markdown(
        df,
        output_dir / "comparison.md",
    )

    relative = relative_comparison(df)

    relative.to_csv(
        output_dir / "relative_comparison.csv",
        index=False,
    )

    print("\nModel comparison:")

    print(
        df.to_string(index=False)
    )

    check_budget(df)

    print("\nRelative comparison:")

    print(
        relative.to_string(index=False)
    )

    plots = {
        "validation_loss": "Validation Loss",
        "perplexity": "Perplexity",
        "accuracy_percent": "Top-1 Accuracy (%)",
        "training_time_seconds": "Training Time (s)",
        "throughput_tokens_per_second": (
            "Input Tokens per Second"
        ),
        "peak_allocated_mib": (
            "Peak Allocated GPU Memory (MiB)"
        ),
        "parameters": "Model Parameters",
    }

    for metric, ylabel in plots.items():

        create_plot(
            df,
            metric,
            ylabel,
            figures_dir,
        )

    print("\nComparison completed successfully.")

    print("Metrics saved to:", output_dir)

    print("Figures saved to:", figures_dir)


if __name__ == "__main__":
    main()
