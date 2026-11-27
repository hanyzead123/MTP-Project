
import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM


class StandardMTPModel(nn.Module):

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
        vocab_size = self.config.vocab_size

        self.additional_heads = nn.ModuleList([
            nn.Linear(
                hidden_size,
                vocab_size,
                bias=False,
            )
            for _ in range(num_heads - 1)
        ])

        self.initialize_heads()

    def initialize_heads(self):

        for head in self.additional_heads:

            nn.init.normal_(
                head.weight,
                mean=0.0,
                std=self.config.initializer_range,
            )

    def forward(
        self,
        input_ids,
        attention_mask=None,
    ):

        backbone_outputs = self.model.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )

        hidden_states = (
            backbone_outputs.last_hidden_state
        )

        # Original GPT-2 next-token prediction head.
        main_logits = self.model.lm_head(
            hidden_states
        )

        all_logits = [main_logits]

        # Additional future-token prediction heads.
        for head in self.additional_heads:

            logits = head(hidden_states)

            all_logits.append(logits)

        return torch.stack(
            all_logits,
            dim=1,
        )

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
