import time

import torch


def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def greedy_generate(
    model,
    input_ids,
    max_new_tokens,
    use_cache,
    use_bf16=True,
):

    if input_ids.ndim != 2:

        raise ValueError(
            "input_ids must have shape [batch, sequence]"
        )

    if input_ids.size(0) == 0:

        raise ValueError("Batch cannot be empty")

    if input_ids.size(1) == 0:

        raise ValueError("Prompt cannot be empty")

    if max_new_tokens <= 0:

        raise ValueError(
            "max_new_tokens must be positive"
        )

    device = input_ids.device

    if device.type != "cuda":

        use_bf16 = False

    elif use_bf16 and not torch.cuda.is_bf16_supported():

        raise RuntimeError(
            "BF16 is not supported on this GPU"
        )

    context_limit = getattr(
        model.config,
        "max_position_embeddings",
        None,
    )

    if context_limit is not None:

        if (
            input_ids.size(1) + max_new_tokens
            > context_limit
        ):

            raise ValueError(
                "Requested sequence exceeds context limit"
            )

    model.eval()

    batch_size = input_ids.size(0)

    prompt_length = input_ids.size(1)

    generated = input_ids.clone()

    cache = None

    forward_calls = 0

    processed_positions = 0

    synchronize(device)

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(device)

        initial_memory = (
            torch.cuda.memory_allocated(device)
            / 1024**2
        )

    else:

        initial_memory = 0.0

    start_time = time.perf_counter()

    first_token_time = None

    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=use_bf16,
    ):

        for step in range(max_new_tokens):

            if use_cache and step > 0:

                current_input = generated[:, -1:]

            else:

                current_input = generated

            attention_mask = torch.ones_like(
                generated
            )

            outputs = model(
                input_ids=current_input,
                attention_mask=attention_mask,
                cache=cache,
                use_cache=use_cache,
                logits_to_keep=1,
                return_dict=True,
            )

            forward_calls += 1

            processed_positions += current_input.numel()

            next_token = outputs.logits[
                :, -1, :
            ].argmax(
                dim=-1,
                keepdim=True,
            )

            if use_cache:

                cache = outputs.cache

                if cache is None:

                    raise RuntimeError(
                        "Expected a KV cache"
                    )

            generated = torch.cat(
                [generated, next_token],
                dim=1,
            )

            del outputs

            if step == 0:

                synchronize(device)

                first_token_time = (
                    time.perf_counter()
                    - start_time
                )

    synchronize(device)

    total_time = (
        time.perf_counter()
        - start_time
    )

    decode_time = max(
        0.0,
        total_time - first_token_time,
    )

    generated_count = (
        batch_size * max_new_tokens
    )

    decode_count = (
        batch_size * (max_new_tokens - 1)
    )

    if device.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated(device)
            / 1024**2
        )

        peak_reserved = (
            torch.cuda.max_memory_reserved(device)
            / 1024**2
        )

    else:

        peak_memory = 0.0

        peak_reserved = 0.0

    cache_length = 0

    if use_cache and cache is not None:

        cache_length = int(
            cache.get_seq_length()
        )

    metrics = {
        "use_cache": use_cache,

        "precision": (
            "bf16" if use_bf16 else "fp32"
        ),

        "batch_size": batch_size,

        "prompt_tokens": prompt_length,

        "generated_tokens": generated_count,

        "forward_calls": forward_calls,

        "processed_token_positions":
            processed_positions,

        "final_cache_length": cache_length,

        "total_time_seconds": total_time,

        "time_to_first_token_seconds":
            first_token_time,

        "decode_time_seconds": decode_time,

        "tokens_per_second": (
            generated_count / total_time
        ),

        "decode_tokens_per_second": (
            decode_count / decode_time
            if decode_time > 0
            else 0.0
        ),

        "initial_allocated_mib": initial_memory,

        "peak_allocated_mib": peak_memory,

        "additional_peak_allocated_mib": (
            max(
                0.0,
                peak_memory - initial_memory,
            )
        ),

        "peak_reserved_mib": peak_reserved,
    }

    return {
        "sequences": generated,

        "new_tokens": generated[:, prompt_length:],

        "metrics": metrics,
    }
