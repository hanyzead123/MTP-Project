
import torch

from tqdm import tqdm

from src.evaluation.metrics import MetricsTracker


def get_main_logits(outputs):
    """
    Return next-token logits for fair evaluation.

    NTP: Tensor [B, T, V]
    MTP: Tensor [B, K, T, V]
    """

    if outputs.ndim == 3:
        return outputs

    if outputs.ndim == 4:
        return outputs[:, 0, :, :]

    raise ValueError("Unsupported model output shape")


@torch.inference_mode()
def evaluate(
    model,
    dataloader,
    device,
    use_bf16=True,
    max_batches=None,
):

    was_training = model.training
    model.eval()

    tracker = MetricsTracker()

    try:

        for index, batch in enumerate(
            tqdm(dataloader, desc="Evaluating")
        ):

            if max_batches is not None:
                if index >= max_batches:
                    break

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch[
                "attention_mask"
            ].to(device)

            targets = batch["targets"][:, 0, :].to(device)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

                logits = get_main_logits(outputs)

            tracker.update(logits, targets)

        return tracker.compute()

    finally:
        model.train(was_training)
