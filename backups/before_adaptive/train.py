
import argparse
import json
import shutil

import torch
import yaml


from src.data.dataset import (
    LanguageModelingDataset,
    create_dataloader,
)
from src.models.factory import build_model
from src.training.losses import build_loss
from src.training.trainer import Trainer

from src.evaluation.evaluator import evaluate

from src.utils.paths import PROJECT_ROOT
from src.utils.seed import set_seed


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/base_ntp.yaml",
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config

    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    training = config["training"]

    set_seed(training["seed"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Mode:", "PILOT" if args.pilot else "FULL")

    use_bf16 = (
        training["precision"] == "bf16"
        and torch.cuda.is_bf16_supported()
    )

    if training["precision"] == "bf16" and not use_bf16:
        raise RuntimeError("BF16 is not supported")

    with open(
        PROJECT_ROOT / config["data"]["config_path"],
        encoding="utf-8",
    ) as file:

        data_config = yaml.safe_load(file)

    data_path = (
        PROJECT_ROOT
        / data_config["dataset"]["processed_path"]
    )

    sequence_length = training["sequence_length"]
    num_heads = config["model"]["num_heads"]

    if sequence_length != data_config[
        "preprocessing"
    ]["sequence_length"]:

        raise ValueError("Sequence length mismatch")

    train_dataset = LanguageModelingDataset(
        data_path / "train.npy",
        sequence_length=sequence_length,
        num_heads=num_heads,
    )

    val_dataset = LanguageModelingDataset(
        data_path / "validation.npy",
        sequence_length=sequence_length,
        num_heads=num_heads,
    )

    train_loader = create_dataloader(
        train_dataset,
        batch_size=training["batch_size"],
        shuffle=True,
        num_workers=training["num_workers"],
        seed=training["seed"],
    )

    val_loader = create_dataloader(
        val_dataset,
        batch_size=training["batch_size"],
        shuffle=False,
        num_workers=training["num_workers"],
        seed=training["seed"],
    )

    model = build_model(config).to(device)
    print("Model:", config["model"]["name"])
    print("Prediction heads:", num_heads)

    print(
    "Total parameters:",
    f"{model.count_parameters():,}",
    )

    print(
    "Trainable parameters:",
    f"{model.count_trainable_parameters():,}",
    )

    if training["gradient_checkpointing"]:
        model.model.gradient_checkpointing_enable()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )


    loss_fn = build_loss(config)

    run_name = "pilot" if args.pilot else "full"

    output_dir = (
        PROJECT_ROOT
        / config["output"]["checkpoint_dir"]
        / run_name
    )

    metrics_dir = (
        PROJECT_ROOT
        / config["output"]["metrics_dir"]
        / run_name
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        config_path,
        metrics_dir / "config.yaml",
    )

    max_steps = (
        config["pilot"]["max_steps"]
        if args.pilot else None
    )

    max_eval_batches = (
        config["pilot"]["max_eval_batches"]
        if args.pilot else None
    )

    print("\nEvaluating pretrained baseline...")

    baseline = evaluate(
        model,
        val_loader,
        device,
        use_bf16=use_bf16,
        max_batches=max_eval_batches,
    )

    print(json.dumps(baseline, indent=4))

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        config=training,
        output_dir=output_dir,
    )

    history = trainer.fit(
        epochs=1 if args.pilot else training["epochs"],
        max_steps=max_steps,
        max_eval_batches=max_eval_batches,
    )

    results = {
        "model": config["model"]["name"],
        "mode": run_name,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "seed": training["seed"],
        "parameters": model.count_parameters(),
        "trainable_parameters": (
            model.count_trainable_parameters()
        ),
        "baseline_validation": baseline,
        "history": history,
        "evaluation_batch_limit": max_eval_batches,
    }

    with open(
        metrics_dir / "results.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(results, file, indent=4)

    print("\nTraining completed successfully!")
    print("Results saved:", metrics_dir / "results.json")


if __name__ == "__main__":
    main()
