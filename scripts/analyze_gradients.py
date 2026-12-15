import argparse
import csv
import json
import math
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from src.models.factory import build_model
from src.training.losses import ntp_loss
from src.data.dataset import (
    LanguageModelingDataset,
    create_dataloader,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.seed import set_seed


def gradient_statistics(grads_1, grads_2):

    dot = 0.0
    norm_1_sq = 0.0
    norm_2_sq = 0.0

    for g1, g2 in zip(grads_1, grads_2):

        if g1 is not None:
            g1 = g1.detach().float()
            norm_1_sq += g1.square().sum().item()

        if g2 is not None:
            g2 = g2.detach().float()
            norm_2_sq += g2.square().sum().item()

        if g1 is not None and g2 is not None:
            dot += (g1 * g2).sum().item()

    norm_1 = math.sqrt(norm_1_sq)
    norm_2 = math.sqrt(norm_2_sq)

    denominator = norm_1 * norm_2

    cosine = dot / denominator if denominator > 0 else 0.0
    cosine = max(-1.0, min(1.0, cosine))

    return {
        "dot_product": dot,
        "cosine_similarity": cosine,
        "ntp_gradient_norm": norm_1,
        "aux_gradient_norm": norm_2,
        "gradient_norm_ratio": (
            norm_2 / max(norm_1, 1e-12)
        ),
        "conflict": int(cosine < 0),
    }


def summarize(rows, auxiliary_weight):

    count = len(rows)

    def mean(key):
        return sum(row[key] for row in rows) / count

    return {
        "measured_batches": count,
        "auxiliary_weight": auxiliary_weight,
        "mean_cosine_similarity": mean(
            "cosine_similarity"
        ),
        "minimum_cosine_similarity": min(
            row["cosine_similarity"] for row in rows
        ),
        "maximum_cosine_similarity": max(
            row["cosine_similarity"] for row in rows
        ),
        "conflict_rate_percent": (
            100.0 * mean("conflict")
        ),
        "mean_ntp_gradient_norm": mean(
            "ntp_gradient_norm"
        ),
        "mean_aux_gradient_norm": mean(
            "aux_gradient_norm"
        ),
        "mean_gradient_norm_ratio": mean(
            "gradient_norm_ratio"
        ),
        "weighted_gradient_norm_ratio": (
            auxiliary_weight
            * mean("gradient_norm_ratio")
        ),
        "mean_ntp_loss": mean("ntp_loss"),
        "mean_aux_loss": mean("aux_loss"),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        default=None,
    )

    parser.add_argument(
        "--batches",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--name",
        required=True,
    )

    args = parser.parse_args()

    if args.batches < 1:
        raise ValueError("batches must be positive")

    with open(
        PROJECT_ROOT / args.config,
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    training = config["training"]

    set_seed(training["seed"])

    if config["model"]["num_heads"] != 2:
        raise ValueError(
            "This diagnostic requires two heads"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = torch.device("cuda")

    use_bf16 = (
        training["precision"] == "bf16"
        and torch.cuda.is_bf16_supported()
    )

    with open(
        PROJECT_ROOT / config["data"]["config_path"],
        encoding="utf-8",
    ) as file:
        data_config = yaml.safe_load(file)

    data_path = (
        PROJECT_ROOT
        / data_config["dataset"]["processed_path"]
    )

    dataset = LanguageModelingDataset(
        data_path / "train.npy",
        sequence_length=training["sequence_length"],
        num_heads=2,
    )

    loader = create_dataloader(
        dataset,
        batch_size=training["batch_size"],
        shuffle=True,
        num_workers=training["num_workers"],
        seed=training["seed"],
    )

    model = build_model(config)

    if args.checkpoint:

        checkpoint = torch.load(
            PROJECT_ROOT / args.checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        del checkpoint

        print("Loaded checkpoint:", args.checkpoint)

    model = model.to(device)

    # Disable dropout for more controlled diagnostics.
    # Gradients remain enabled.
    model.eval()

    shared_parameters = [
        parameter
        for parameter in model.model.parameters()
        if parameter.requires_grad
    ]

    auxiliary_weight = config["loss"]["head_weights"][1]

    rows = []

    print("Model:", config["model"]["name"])
    print("GPU:", torch.cuda.get_device_name(0))
    print("Auxiliary weight:", auxiliary_weight)
    print("Measured batches:", args.batches)

    print(
        "Shared parameter count:",
        sum(p.numel() for p in shared_parameters),
    )

    for batch_index, batch in enumerate(
        tqdm(loader, desc="Analyzing gradients")
    ):

        if batch_index >= args.batches:
            break

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch[
            "attention_mask"
        ].to(device)

        targets = batch["targets"].to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            loss_1 = ntp_loss(
                outputs[:, 0],
                targets[:, 0],
            )

            loss_2 = ntp_loss(
                outputs[:, 1],
                targets[:, 1],
            )

        grads_1 = torch.autograd.grad(
            loss_1,
            shared_parameters,
            retain_graph=True,
            allow_unused=True,
        )

        grads_2 = torch.autograd.grad(
            loss_2,
            shared_parameters,
            retain_graph=False,
            allow_unused=True,
        )

        statistics = gradient_statistics(
            grads_1,
            grads_2,
        )

        row = {
            "batch": batch_index + 1,
            "ntp_loss": loss_1.item(),
            "aux_loss": loss_2.item(),
            **statistics,
        }

        rows.append(row)

        del grads_1
        del grads_2
        del outputs
        del loss_1
        del loss_2

    if not rows:
        raise RuntimeError("No batches were measured")

    summary = summarize(
        rows,
        auxiliary_weight,
    )

    summary["model"] = config["model"]["name"]
    summary["checkpoint"] = args.checkpoint
    summary["seed"] = training["seed"]
    summary["diagnostic_mode"] = "eval"
    summary["gradient_scope"] = (
        "shared_pretrained_parameters"
    )

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "metrics"
        / "phase2"
        / "gradient_analysis"
        / args.name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    with open(
        output_dir / "per_batch.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nGradient analysis results:")

    print(json.dumps(summary, indent=4))

    print("\nResults saved:", output_dir)


if __name__ == "__main__":
    main()