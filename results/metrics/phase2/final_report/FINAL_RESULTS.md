# Phase 2 Final Experimental Results

## Experimental Setup

- Backbone: GPT-2 Small
- Dataset: WikiText-2
- Sequence length: 128
- Epochs: 1
- Random seeds: 42, 123, 2026
- Optimizer steps per full run: 1174
- Training tokens per full run: 2403584
- Validation tokens per run: 248448
- Test tokens per run: 284544
- GPU: NVIDIA RTX 4060 Laptop GPU
- Precision: BF16

## Main Results

| Model | Validation accuracy (%) | Test accuracy (%) | Test top-5 (%) | Test perplexity |
|---|---|---|---|---|
| Base NTP | 39.153867 +/- 0.087880 | 39.478839 +/- 0.017601 | 60.779469 +/- 0.032760 | 29.208982 +/- 0.040337 |
| Standard MTP | 38.848102 +/- 0.057073 | 39.165003 +/- 0.010290 | 60.375197 +/- 0.057633 | 30.349452 +/- 0.066778 |
| SP-MTP | 39.146756 +/- 0.063152 | 39.463844 +/- 0.010979 | 60.786147 +/- 0.041726 | 29.199819 +/- 0.042501 |
| GN-SP-MTP | 39.155880 +/- 0.069803 | 39.474504 +/- 0.016549 | 60.789427 +/- 0.026779 | 29.204333 +/- 0.046231 |

## Architecture Comparison

| model | heads | total_parameters | auxiliary_parameters | shared_projection | adaptive_weighting | parameter_reduction_vs_standard_pct |
|---|---|---|---|---|---|---|
| Base NTP | 1 | 124439808 | 0 | False | False | 23.673971 |
| Standard MTP | 2 | 163037184 | 38597376 | False | False | 0.000000 |
| SP-MTP | 2 | 125029632 | 589824 | True | False | 23.312199 |
| GN-SP-MTP | 2 | 125029632 | 589824 | True | True | 23.312199 |

## Training Efficiency

| model | time_mean | time_std | throughput_mean | throughput_std | memory_mean | memory_std |
|---|---|---|---|---|---|---|
| Base NTP | 417.734337 | 10.332193 | 5756.174070 | 140.469240 | 2560.118164 | 0.000000 |
| Standard MTP | 542.051649 | 7.866278 | 4434.853248 | 63.979542 | 3301.778320 | 0.000000 |
| SP-MTP | 490.922132 | 9.933398 | 4897.386690 | 98.386531 | 2644.153320 | 0.000000 |
| GN-SP-MTP | 563.330855 | 23.122469 | 4271.439813 | 171.914618 | 2679.525391 | 0.000000 |

## Evaluation Efficiency

| model | evaluation_time_mean | evaluation_time_std | throughput_mean | throughput_std | memory_mean | memory_std |
|---|---|---|---|---|---|---|
| Base NTP | 13.710878 | 0.907094 | 20815.579674 | 1415.810961 | 608.718750 | 0.000000 |
| Standard MTP | 17.489059 | 0.346771 | 16274.063778 | 320.372745 | 805.797852 | 0.000000 |
| SP-MTP | 17.530857 | 0.353680 | 16235.486049 | 330.779228 | 660.047852 | 0.000000 |
| GN-SP-MTP | 17.578975 | 0.330527 | 16190.387379 | 301.432493 | 660.047852 | 0.000000 |

## Paired Accuracy Differences

| split | candidate | baseline | seed_42_difference_pp | seed_123_difference_pp | seed_2026_difference_pp | mean_difference_pp | std_difference_pp | wins | ties | losses |
|---|---|---|---|---|---|---|---|---|---|---|
| validation | SP-MTP | Base NTP | 0.026967 | -0.048300 | 0.000000 | -0.007111 | 0.038134 | 1 | 1 | 1 |
| validation | SP-MTP | Standard MTP | 0.319584 | 0.293422 | 0.282957 | 0.298654 | 0.018866 | 3 | 0 | 0 |
| validation | GN-SP-MTP | Base NTP | 0.016502 | -0.021735 | 0.011270 | 0.002012 | 0.020732 | 2 | 0 | 1 |
| validation | GN-SP-MTP | Standard MTP | 0.309119 | 0.319986 | 0.294227 | 0.307777 | 0.012932 | 3 | 0 | 0 |
| test | SP-MTP | Base NTP | -0.007732 | -0.015815 | -0.021438 | -0.014995 | 0.006890 | 0 | 0 | 3 |
| test | SP-MTP | Standard MTP | 0.295561 | 0.306104 | 0.294858 | 0.298841 | 0.006300 | 3 | 0 | 0 |
| test | GN-SP-MTP | Base NTP | 0.014409 | 0.006326 | -0.033738 | -0.004334 | 0.025783 | 2 | 0 | 1 |
| test | GN-SP-MTP | Standard MTP | 0.317701 | 0.328244 | 0.282557 | 0.309501 | 0.023922 | 3 | 0 | 0 |

## Full-Epoch Ablations

| experiment | seed | accuracy | loss | perplexity | optimizer_steps | training_tokens | validation_tokens | training_time | gpu_memory | mean_auxiliary_weight | mean_gradient_ratio | mean_gradient_cosine |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base NTP | 42 | 39.133742 | 3.385965 | 29.546492 | 1174 | 2403584 | 248448 | 412.883049 | 2560.118164 | nan | nan | nan |
| Standard MTP | 42 | 38.841126 | 3.426681 | 30.774332 | 1174 | 2403584 | 248448 | 535.648977 | 3301.778320 | nan | nan | nan |
| SP-MTP 0.50 | 42 | 38.732049 | 3.434113 | 31.003894 | 1174 | 2403584 | 248448 | 493.113190 | 2644.153320 | nan | nan | nan |
| SP-MTP 0.10 | 42 | 39.063305 | 3.389845 | 29.661351 | 1174 | 2403584 | 248448 | 532.530708 | 2644.153320 | nan | nan | nan |
| SP-MTP 0.01 | 42 | 39.160710 | 3.385565 | 29.534676 | 1174 | 2403584 | 248448 | 482.524800 | 2644.153320 | nan | nan | nan |
| Matched Static | 42 | 39.139377 | 3.385609 | 29.535975 | 1174 | 2403584 | 248448 | 512.788086 | 2644.153320 | nan | nan | nan |
| GN-SP-MTP | 42 | 39.150245 | 3.385687 | 29.538269 | 1174 | 2403584 | 248448 | 554.499174 | 2679.525391 | 0.008475 | 0.010000 | -0.000969 |

## Conclusions

GN-SP-MTP consistently improves test accuracy over Standard MTP across all three seeds.

GN-SP-MTP achieves comparable next-token predictive quality to Base NTP, but does not establish statistically reliable superiority.

Shared projection reduces total parameter overhead and auxiliary parameter count.

Adaptive weighting controls hidden-state gradient magnitude but introduces additional training overhead.

The study is limited to GPT-2 Small, WikiText-2, one training epoch and three random seeds.

Evaluation throughput includes full model forward passes and metric computation; it is not autoregressive generation throughput.
