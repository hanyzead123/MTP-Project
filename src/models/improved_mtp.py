import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM


class ImprovedMTPModel(nn.Module):

    def __init__(self, model_path, num_heads=2):
        super().__init__()

        if num_heads < 2:
            raise ValueError(
                "MTP requires at least two prediction heads"
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
        )

        self.config = self.model.config
        self.num_heads = num_heads

        hidden_size = self.config.hidden_size

        self.future_transforms = nn.ModuleList([
            nn.Linear(
                hidden_size,
                hidden_size,
                bias=False,
            )
            for _ in range(num_heads - 1)
        ])

        self.initialize_heads()

    def initialize_heads(self):

        for transform in self.future_transforms:
            nn.init.eye_(transform.weight)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        return_hidden_states=False,
    ):

        backbone_outputs = self.model.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )

        hidden_states = backbone_outputs.last_hidden_state

        main_logits = self.model.lm_head(hidden_states)

        all_logits = [main_logits]

        for transform in self.future_transforms:

            future_hidden_states = transform(hidden_states)

            future_logits = self.model.lm_head(
                future_hidden_states
            )

            all_logits.append(future_logits)

        logits = torch.stack(
            all_logits,
            dim=1,
        )

        if return_hidden_states:
            return logits, hidden_states

        return logits

    def count_parameters(self):

        return sum(
            p.numel()
            for p in self.parameters()
        )

    def count_trainable_parameters(self):

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )