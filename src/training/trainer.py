
import json
import math
from pathlib import Path

import torch

from tqdm import tqdm

from src.evaluation.evaluator import evaluate
from src.training.adaptive_loss import adaptive_mtp_loss
from src.utils.gpu import (
    Timer,
    reset_gpu_memory,
    get_gpu_memory,
)


class Trainer:

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        loss_fn,
        optimizer,
        device,
        config,
        output_dir,
    ):

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.loss_fn = loss_fn
        self.optimizer = optimizer

        self.device = device
        self.config = config

        self.adaptive_config = config.get(
            "adaptive_loss", {}
        )

        self.adaptive_enabled = (
            self.adaptive_config.get(
                "enabled", False
            )
        )

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.accumulation_steps = config[
            "gradient_accumulation_steps"
        ]

        self.use_bf16 = (
            config["precision"] == "bf16"
            and torch.cuda.is_bf16_supported()
        )

        self.global_step = 0
        self.history = []

    def train_epoch(self, epoch, max_steps=None):

        self.model.train()

        self.optimizer.zero_grad(set_to_none=True)

        reset_gpu_memory()

        timer = Timer()
        timer.start()

        total_loss = 0.0

        adaptive_totals = {}

        adaptive_count = 0
        total_sequences = 0
        total_input_tokens = 0

        group_sequences = 0
        total_batches = len(self.train_loader)

        initial_step = self.global_step

        progress = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch}",
        )

        for batch_index, batch in enumerate(progress):

            input_ids = batch["input_ids"].to(self.device)

            attention_mask = batch[
                "attention_mask"
            ].to(self.device)

            targets = batch["targets"].to(self.device)

            batch_size = input_ids.size(0)

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.use_bf16,
            ):

                if self.adaptive_enabled:

                    outputs, hidden_states = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        return_hidden_states=True,
                    )

                    loss, adaptive_details = adaptive_mtp_loss(
                        outputs,
                        targets,
                        hidden_states,
                        target_ratio=self.adaptive_config.get(
                            "target_ratio", 0.05
                        ),
                        max_weight=self.adaptive_config.get(
                            "max_weight", 0.5
                        ),
                        epsilon=self.adaptive_config.get(
                            "epsilon", 1e-8
                        ),
                    )

                else:

                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                    )

                    loss = self.loss_fn(
                        outputs, targets
                    )

            if self.adaptive_enabled:

                for key, value in adaptive_details.items():

                    adaptive_totals[key] = (
                        adaptive_totals.get(key, 0.0)
                        + value.item() * batch_size
                    )

                adaptive_count += batch_size

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss detected")

            # Accumulate sequence-weighted gradients.
            # All current sequences have equal valid length.
            (loss * batch_size).backward()

            total_loss += loss.item() * batch_size
            total_sequences += batch_size
            group_sequences += batch_size

            total_input_tokens += input_ids.numel()

            should_update = (
                (batch_index + 1)
                % self.accumulation_steps == 0
                or batch_index + 1 == total_batches
            )

            if should_update:

                # Normalize gradients, including the
                # final partial accumulation group.
                for parameter in self.model.parameters():

                    if parameter.grad is not None:
                        parameter.grad.div_(group_sequences)

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["max_grad_norm"],
                    error_if_nonfinite=True,
                )

                self.optimizer.step()

                self.optimizer.zero_grad(set_to_none=True)

                group_sequences = 0
                self.global_step += 1

                progress.set_postfix(
                    loss=f"{total_loss / total_sequences:.4f}",
                    step=self.global_step,
                )

                if max_steps is not None:

                    completed = (
                        self.global_step - initial_step
                    )

                    if completed >= max_steps:
                        break

        elapsed = timer.stop()

        adaptive_metrics = {}

        if self.adaptive_enabled and adaptive_count:

            adaptive_metrics = {
                f"mean_{key}": value / adaptive_count
                for key, value in adaptive_totals.items()
            }

        return {
            "epoch": epoch,
            "train_objective_loss": (
                total_loss / total_sequences
            ),
            "optimizer_steps": (
                self.global_step - initial_step
            ),
            "global_step": self.global_step,
            "training_time_seconds": elapsed,
            "input_tokens": total_input_tokens,
            "training_tokens_per_second": (
                total_input_tokens / elapsed
            ),
            **get_gpu_memory(),
            **adaptive_metrics,
        }

    def save_checkpoint(self, name):

        path = self.output_dir / name

        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": (
                    self.optimizer.state_dict()
                ),
                "global_step": self.global_step,
                "config": self.config,
                "history": self.history,
            },
            path,
        )

        print("Checkpoint saved:", path)

    def fit(
        self,
        epochs=1,
        max_steps=None,
        max_eval_batches=None,
    ):

        for epoch in range(1, epochs + 1):

            train_metrics = self.train_epoch(
                epoch,
                max_steps=max_steps,
            )

            val_metrics = evaluate(
                self.model,
                self.val_loader,
                self.device,
                use_bf16=self.use_bf16,
                max_batches=max_eval_batches,
            )

            result = {
                "train": train_metrics,
                "validation": val_metrics,
            }

            self.history.append(result)

            print(json.dumps(result, indent=4))

            self.save_checkpoint(
                f"epoch_{epoch}.pt"
            )

            with open(
                self.output_dir / "history.json",
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    self.history,
                    file,
                    indent=4,
                )

        return self.history
