# Bonus: KV Cache Inference Optimization

## Experimental Setup

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- PyTorch: 2.14.1+cu126
- Transformers: 5.24.1
- Precision: FP32
- Checkpoint seed: 42
- Batch size: 1
- Decoding: fixed-length greedy
- Prompt lengths: 32, 128, 256, 512, 768
- Generation lengths: 32, 64, 128
- Warmups per mode: 2
- Measured repetitions per mode: 5
- Additional training: None

## Main Results

| model | configurations | measured_pairs | faster_configurations | faster_configurations_percent | exact_matches | token_agreement_percent | maximum_median_speedup | best_prompt_tokens | best_generated_tokens | best_workload_latency_reduction_percent |
|---|---|---|---|---|---|---|---|---|---|---|
| Base NTP | 15 | 75 | 12 | 80.0000 | 75 | 100.0000 | 4.1158 | 768 | 128 | 75.4107 |
| Standard MTP | 15 | 75 | 10 | 66.6667 | 75 | 100.0000 | 4.1804 | 768 | 128 | 75.8733 |
| SP-MTP | 15 | 75 | 13 | 86.6667 | 75 | 100.0000 | 3.8655 | 768 | 128 | 74.2250 |
| GN-SP-MTP | 15 | 75 | 10 | 66.6667 | 75 | 100.0000 | 3.7147 | 768 | 128 | 73.2555 |

## Workload Dependence

| prompt_tokens | configurations | faster_configurations | mean_configuration_median_speedup | minimum_median_speedup | maximum_median_speedup | exact_matches |
|---|---|---|---|---|---|---|
| 32.0000 | 12.0000 | 1.0000 | 0.9196 | 0.8598 | 1.0324 | 60.0000 |
| 128.0000 | 12.0000 | 9.0000 | 1.0426 | 0.9297 | 1.1646 | 60.0000 |
| 256.0000 | 12.0000 | 11.0000 | 1.4178 | 0.9497 | 1.5804 | 60.0000 |
| 512.0000 | 12.0000 | 12.0000 | 2.5250 | 2.1758 | 2.9447 | 60.0000 |
| 768.0000 | 12.0000 | 12.0000 | 3.7667 | 3.3041 | 4.1804 | 60.0000 |

## Best Observed Workload

- Model: Standard MTP
- Prompt tokens: 768
- Generated tokens: 128
- Median speedup: 4.1804x
- Mean latency reduction: 75.8733%

## Correctness

| model | measured_pairs | exact_matches | token_agreement_percent |
|---|---|---|---|
| Base NTP | 75 | 75 | 100.0000 |
| Standard MTP | 75 | 75 | 100.0000 |
| SP-MTP | 75 | 75 | 100.0000 |
| GN-SP-MTP | 75 | 75 | 100.0000 |

Exact sequence matches: 300/300.

Mean generated-token agreement: 100.00%.

## Conclusions

KV caching improved median generation performance in 45/60 configurations.

The strongest benefits occurred for longer prompts.

Short prompts can experience a slowdown because cache-management overhead may outweigh savings.

FP32 was selected after exploratory precision diagnostics. BF16 experiments showed sequence divergence for some prompts.

The optimization uses existing Hugging Face DynamicCache functionality and does not introduce a new caching algorithm.

Only the primary next-token predictor is used.

## Limitations

- One GPU and one checkpoint seed per model.
- Synthetic prompts rather than diverse real workloads.
- Five timing repetitions per workload.
- Fixed-length greedy decoding.
- FP32 selection followed exploratory diagnostics.
- Auxiliary MTP decoding is not benchmarked.
- Timing variation can affect cross-model comparisons.
- Results do not guarantee identical outputs for all possible prompts or precision settings.
