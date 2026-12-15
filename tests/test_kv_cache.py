import pytest
import torch

from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
)

from bonus.kv_cache import greedy_generate


@pytest.fixture
def tiny_model():

    torch.manual_seed(42)

    config = GPT2Config(
        vocab_size=128,
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=4,
        bos_token_id=0,
        eos_token_id=1,
    )

    return GPT2LMHeadModel(config).eval()


def test_cached_generation_length(tiny_model):

    prompt = torch.tensor([[2, 5, 7, 9]])

    result = greedy_generate(
        tiny_model,
        prompt,
        max_new_tokens=8,
        use_cache=True,
        use_bf16=False,
    )

    assert result["sequences"].shape == (1, 12)

    assert result["new_tokens"].shape == (1, 8)


def test_cached_uncached_equivalence(tiny_model):

    prompt = torch.tensor([[2, 5, 7, 9, 11]])

    uncached = greedy_generate(
        tiny_model,
        prompt,
        max_new_tokens=8,
        use_cache=False,
        use_bf16=False,
    )

    cached = greedy_generate(
        tiny_model,
        prompt,
        max_new_tokens=8,
        use_cache=True,
        use_bf16=False,
    )

    assert torch.equal(
        uncached["sequences"],
        cached["sequences"],
    )


def test_prompt_preservation(tiny_model):

    prompt = torch.tensor([[3, 6, 9, 12]])

    result = greedy_generate(
        tiny_model,
        prompt,
        max_new_tokens=4,
        use_cache=True,
        use_bf16=False,
    )

    assert torch.equal(
        result["sequences"][:, :4],
        prompt,
    )


def test_processed_positions(tiny_model):

    prompt = torch.tensor([[2, 5, 7, 9]])

    uncached = greedy_generate(
        tiny_model,
        prompt,
        max_new_tokens=5,
        use_cache=False,
        use_bf16=False,
    )

    cached = greedy_generate(
        tiny_model,
        prompt,
        max_new_tokens=5,
        use_cache=True,
        use_bf16=False,
    )

    expected_uncached = sum(
        4 + i for i in range(5)
    )

    expected_cached = 4 + 5 - 1

    assert (
        uncached["metrics"]["processed_token_positions"]
        == expected_uncached
    )

    assert (
        cached["metrics"]["processed_token_positions"]
        == expected_cached
    )

    assert expected_cached < expected_uncached


def test_cache_length(tiny_model):

    prompt = torch.tensor([[2, 5, 7, 9]])

    result = greedy_generate(
        tiny_model,
        prompt,
        max_new_tokens=5,
        use_cache=True,
        use_bf16=False,
    )

    assert (
        result["metrics"]["final_cache_length"]
        == 8
    )


def test_metrics(tiny_model):

    result = greedy_generate(
        tiny_model,
        torch.tensor([[3, 6, 9]]),
        max_new_tokens=4,
        use_cache=True,
        use_bf16=False,
    )

    metrics = result["metrics"]

    assert metrics["prompt_tokens"] == 3

    assert metrics["generated_tokens"] == 4

    assert metrics["forward_calls"] == 4

    assert metrics["total_time_seconds"] > 0

    assert metrics["tokens_per_second"] > 0

    assert (
        metrics["time_to_first_token_seconds"]
        > 0
    )

    assert metrics["decode_time_seconds"] >= 0


def test_invalid_generation_length(tiny_model):

    with pytest.raises(ValueError):

        greedy_generate(
            tiny_model,
            torch.tensor([[2, 3]]),
            max_new_tokens=0,
            use_cache=True,
            use_bf16=False,
        )


def test_context_limit(tiny_model):

    with pytest.raises(ValueError):

        greedy_generate(
            tiny_model,
            torch.ones(
                (1, 60),
                dtype=torch.long,
            ),
            max_new_tokens=8,
            use_cache=True,
            use_bf16=False,
        )


def test_no_cache_contamination(tiny_model):

    prompt = torch.tensor([[3, 6, 9, 12]])

    first = greedy_generate(
        tiny_model,
        prompt,
        max_new_tokens=6,
        use_cache=True,
        use_bf16=False,
    )

    second = greedy_generate(
        tiny_model,
        prompt,
        max_new_tokens=6,
        use_cache=True,
        use_bf16=False,
    )

    assert torch.equal(
        first["sequences"],
        second["sequences"],
    )
