
import argparse
import json
from pathlib import Path

import torch
import yaml

from src.models.factory import build_model

from src.data.dataset import (
    LanguageModelingDataset,
    create_dataloader,
)

from src.evaluation.evaluator import evaluate
from src.utils.paths import PROJECT_ROOT
from src.utils.seed import set_seed
from src.utils.gpu import (
    Timer,
    reset_gpu_memory,
    get_gpu_memory,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/base_ntp.yaml",
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
    )

    args = parser.parse_args()

    with open(
        PROJECT_ROOT / args.config,
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    training = config["training"]

    set_seed(training["seed"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = torch.device("cuda")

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

    dataset = LanguageModelingDataset(
        data_path / f"{args.split}.npy",
        sequence_length=training["sequence_length"],
        num_heads=config["model"]["num_heads"],
    )

    dataloader = create_dataloader(
        dataset,
        batch_size=training["batch_size"],
        shuffle=False,
        num_workers=training["num_workers"],
        seed=training["seed"],
    )


    model = build_model(config)


    checkpoint_path = PROJECT_ROOT / args.checkpoint

    print("Loading checkpoint:", checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    global_step = checkpoint["global_step"]

    del checkpoint

    model = model.to(device)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Split:", args.split)
    print("Checkpoint step:", global_step)

    reset_gpu_memory()

    timer = Timer()
    timer.start()

    metrics = evaluate(
        model,
        dataloader,
        device,
        use_bf16=use_bf16,
    )

    elapsed = timer.stop()

    metrics.update({
        "evaluation_time_seconds": elapsed,

        "evaluation_tokens_per_second": (
            metrics["total_tokens"] / elapsed
        ),

        **get_gpu_memory(),
    })

    results = {
        "model": config["model"]["name"],
        "checkpoint": str(args.checkpoint),
        "global_step": global_step,
        "split": args.split,
        "metrics": metrics,
    }

    print(json.dumps(results, indent=4))

    output_dir = (
        PROJECT_ROOT
        / config["output"]["metrics_dir"]
        / "independent_evaluation"
        / checkpoint_path.parent.name
        / checkpoint_path.stem
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / f"{args.split}.json"

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=4)

    print("Results saved:", output_path)


if __name__ == "__main__":
    main()
