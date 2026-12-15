import math

import torch
import torch.nn.functional as F


def perplexity(mean_loss):
    return math.exp(mean_loss)


@torch.no_grad()
def token_accuracy(logits, targets):

    predictions = logits.argmax(dim=-1)
    valid = targets != -100

    correct = (
        (predictions == targets) & valid
    ).sum().item()

    total = valid.sum().item()

    return correct / total if total else 0.0


class MetricsTracker:

    def __init__(self):
        self.reset()

    def reset(self):

        self.total_loss = 0.0
        self.correct_tokens = 0
        self.correct_top5_tokens = 0
        self.total_tokens = 0

    @torch.no_grad()
    def update(self, logits, targets):

        logits = logits.detach()
        targets = targets.detach()

        valid = targets != -100

        count = valid.sum().item()

        if count == 0:
            return

        loss_sum = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )

        predictions = logits.argmax(dim=-1)

        correct = (
            (predictions == targets) & valid
        ).sum().item()

        k = min(5, logits.size(-1))

        top5_predictions = logits.topk(
            k=k,
            dim=-1,
        ).indices

        top5_correct = (
            (
                top5_predictions
                == targets.unsqueeze(-1)
            ).any(dim=-1)
            & valid
        ).sum().item()

        self.total_loss += loss_sum.item()
        self.correct_tokens += correct
        self.correct_top5_tokens += top5_correct
        self.total_tokens += count

    def compute(self):

        if self.total_tokens == 0:
            raise ValueError("No valid tokens evaluated")

        mean_loss = self.total_loss / self.total_tokens

        return {
            "loss": mean_loss,
            "perplexity": perplexity(mean_loss),

            "accuracy": (
                self.correct_tokens / self.total_tokens
            ),

            "top5_accuracy": (
                self.correct_top5_tokens / self.total_tokens
            ),

            "correct_tokens": self.correct_tokens,

            "correct_top5_tokens": self.correct_top5_tokens,

            "total_tokens": self.total_tokens,
        }
