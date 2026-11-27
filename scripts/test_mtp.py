
import torch
import yaml

from src.models.standard_mtp import StandardMTPModel
from src.models.base_ntp import BaseNTPModel

from src.training.losses import mtp_loss

from src.evaluation.metrics import (
    perplexity,
    token_accuracy,
)

from src.data.dataset import (
    LanguageModelingDataset,
    create_dataloader,
)

from src.utils.paths import PROJECT_ROOT
from src.utils.seed import set_seed


def main():

    with open(
        PROJECT_ROOT / "configs/standard_mtp.yaml",
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(file)

    training = config["training"]

    set_seed(training["seed"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = torch.device("cuda")

    use_bf16 = torch.cuda.is_bf16_supported()

    print("GPU:", torch.cuda.get_device_name(0))
    print("BF16 supported:", use_bf16)

    model_path = (
        PROJECT_ROOT
        / config["model"]["pretrained_path"]
    )

    model = StandardMTPModel(
        model_path,
        num_heads=config["model"]["num_heads"],
    ).to(device)

    print(
        "Total parameters:",
        f"{model.count_parameters():,}",
    )

    print(
        "Trainable parameters:",
        f"{model.count_trainable_parameters():,}",
    )

    dataset = LanguageModelingDataset(
        PROJECT_ROOT
        / "data/processed/wikitext2/train.npy",
        sequence_length=training["sequence_length"],
        num_heads=config["model"]["num_heads"],
    )

    loader = create_dataloader(
        dataset,
        batch_size=training["batch_size"],
        shuffle=False,
        num_workers=0,
        seed=training["seed"],
    )

    batch = next(iter(loader))

    input_ids = batch["input_ids"].to(device)

    attention_mask = batch[
        "attention_mask"
    ].to(device)

    targets = batch["targets"].to(device)

    # Verify that the original next-token head
    # behaves identically before training.
    base = BaseNTPModel(model_path).to(device)

    base.eval()
    model.eval()

    with torch.inference_mode():

        base_logits = base(
            input_ids,
            attention_mask,
        )

        mtp_logits = model(
            input_ids,
            attention_mask,
        )

        torch.testing.assert_close(
            base_logits,
            mtp_logits[:, 0],
            rtol=1e-5,
            atol=1e-5,
        )

    print("\nInitial Head 1 equivalence: PASSED")

    del base
    del base_logits
    del mtp_logits

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model.train()
    model.zero_grad(set_to_none=True)

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=use_bf16,
    ):

        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        loss, details = mtp_loss(
            logits,
            targets,
            head_weights=config["loss"]["head_weights"],
            return_details=True,
        )

    print("\nInput shape:", input_ids.shape)
    print("Targets shape:", targets.shape)
    print("Logits shape:", logits.shape)

    assert logits.shape[:-1] == targets.shape

    assert logits.shape[-1] == model.config.vocab_size

    assert torch.isfinite(loss).item()

    print("\nHead 1 loss:", details["head_1_loss"])
    print("Head 2 loss:", details["head_2_loss"])
    print("Total MTP loss:", loss.item())

    print(
        "Head 1 perplexity:",
        perplexity(details["head_1_loss"]),
    )

    print(
        "Head 1 accuracy:",
        f"{token_accuracy(logits[:, 0], targets[:, 0]) * 100:.2f}%",
    )

    print(
        "Head 2 accuracy:",
        f"{token_accuracy(logits[:, 1], targets[:, 1]) * 100:.2f}%",
    )

    print("\nRunning backward pass...")

    loss.backward()

    groups = {
        "Shared backbone": (
            model.model.transformer.parameters()
        ),
        "Main prediction head": (
            model.model.lm_head.parameters()
        ),
        "Auxiliary prediction heads": (
            model.additional_heads.parameters()
        ),
    }

    for name, parameters in groups.items():

        gradients = [
            p.grad
            for p in parameters
            if p.grad is not None
        ]

        assert len(gradients) > 0

        assert all(
            torch.isfinite(g).all().item()
            for g in gradients
        )

        assert any(
            torch.count_nonzero(g).item() > 0
            for g in gradients
        )

        print(f"{name} gradient flow: PASSED")

    torch.cuda.synchronize()

    print(
        "\nPeak GPU allocated memory:",
        round(
            torch.cuda.max_memory_allocated()
            / 1024**2,
            2,
        ),
        "MiB",
    )

    print(
        "Peak GPU reserved memory:",
        round(
            torch.cuda.max_memory_reserved()
            / 1024**2,
            2,
        ),
        "MiB",
    )

    print("\nAll Standard MTP smoke tests passed!")


if __name__ == "__main__":
    main()
