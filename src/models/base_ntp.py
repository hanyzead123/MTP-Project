
import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM


class BaseNTPModel(nn.Module):

    def __init__(self, model_path):
        super().__init__()

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
        )

        self.config = self.model.config

    def forward(
        self,
        input_ids,
        attention_mask=None,
    ):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )

        return outputs.logits

    def count_parameters(self):
        return sum(
            p.numel() for p in self.parameters()
        )

    def count_trainable_parameters(self):
        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )
