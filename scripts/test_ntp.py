
import torch

from src.models.base_ntp import BaseNTPModel
from src.training.losses import ntp_loss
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

    set_seed(42)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "BF16 supported:",
        torch.cuda.is_bf16_supported(),
    )

    torch.cuda.reset_peak_memory_stats()

    model = BaseNTPModel(
        PROJECT_ROOT / "pretrained/gpt2-small"
    ).to(device)

    model.train()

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
        sequence_length=128,
        num_heads=1,
    )

    loader = create_dataloader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        seed=42,
    )

    batch = next(iter(loader))

    input_ids = batch["input_ids"].to(device)

    attention_mask = batch[
        "attention_mask"
    ].to(device)

    targets = batch["targets"][:, 0, :].to(device)

    print("\nInput shape:", input_ids.shape)
    print("Targets shape:", targets.shape)

    use_bf16 = torch.cuda.is_bf16_supported()

    # Forward pass
    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=use_bf16,
    ):
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        loss = ntp_loss(logits, targets)

    print("Logits shape:", logits.shape)

    assert logits.shape == (
        2, 128, model.config.vocab_size
    )

    assert torch.isfinite(loss).item()

    print("\nLoss:", loss.item())
    print("Perplexity:", perplexity(loss.item()))

    accuracy = token_accuracy(logits, targets)

    print(f"Top-1 accuracy: {accuracy * 100:.2f}%")

    print("\nRunning backward pass...")

    model.zero_grad(set_to_none=True)

    loss.backward()

    gradients = [
        p.grad
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]

    assert len(gradients) > 0

    assert all(
        torch.isfinite(grad).all().item()
        for grad in gradients
    ), "Non-finite gradients detected"

    assert any(
        torch.count_nonzero(grad).item() > 0
        for grad in gradients
    ), "All gradients are zero"

    print("Gradient flow: PASSED")

    torch.cuda.synchronize()

    print(
        "Peak GPU allocated memory:",
        round(
            torch.cuda.max_memory_allocated()
            / 1024**2,
            2,
        ),
        "MB",
    )

    print(
        "Peak GPU reserved memory:",
        round(
            torch.cuda.max_memory_reserved()
            / 1024**2,
            2,
        ),
        "MB",
    )

    print("\nAll Base NTP smoke tests passed!")


if __name__ == "__main__":
    main()
