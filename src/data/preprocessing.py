
import numpy as np


def tokenize_split(dataset, tokenizer):
    """
    Convert one dataset split into a continuous
    stream of GPT-2 token IDs.
    """

    texts = dataset["text"]

    # Preserve the original text order and line breaks.
    text = "\n".join(texts)

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )

    return np.asarray(token_ids, dtype=np.int32)


def create_sequences(
    token_ids,
    sequence_length=128,
    max_prediction_offset=2,
    stride=128,
):
    """
    Create fixed-length blocks containing input tokens
    and additional future tokens for MTP targets.
    """

    block_length = (
        sequence_length + max_prediction_offset
    )

    sequences = []

    for start in range(
        0,
        len(token_ids) - block_length + 1,
        stride,
    ):
        block = token_ids[start:start + block_length]
        sequences.append(block)

    if not sequences:
        return np.empty(
            (0, block_length),
            dtype=np.int32,
        )

    return np.stack(sequences)
