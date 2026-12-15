# Phase 2 — Complete Research and Implementation Guide

**AIE417 / AIE418 Final Project | MTP Project**  
**Status:** Phase 2 implementation, training, evaluation and numerical reporting completed, 12 December 2026. Bonus not included.  
**Recommended repository location:** `paper/PHASE2_EXPLAINED.md`

This document records what we actually implemented, why we chose it, the research behind the decisions, all major experiments, and how to interpret and reproduce the results. It is a technical handover and study guide, not the final IEEE paper.

## 1. Executive summary

We started with a pretrained GPT-2 Small next-token prediction (NTP) baseline and a two-head Standard Multi-Token Prediction (MTP) model. Standard MTP performed worse on the main next-token task and added a large vocabulary projection. Phase 2 investigated two improvements:

1. **SP-MTP (Shared Projection MTP):** reuse GPT-2's pretrained vocabulary projection for the second prediction head, adding only an identity-initialized hidden-to-hidden linear transformation.
2. **GN-SP-MTP (Gradient-Norm-Aware Shared Projection MTP):** use the same architecture but dynamically scale the auxiliary loss to limit its gradient magnitude at the shared hidden representation.

Our final candidate was GN-SP-MTP with target gradient ratio 0.01, selected using validation results before final test evaluation. We used three seeds (42, 123, 2026). The model consistently improved over Standard MTP, while approximately matching NTP predictive quality. It did **not** establish superiority over NTP in held-out Top-1 accuracy.

| Main outcome | Result |
|---|---:|
| GN-SP-MTP mean validation Top-1 | 39.155880% |
| NTP mean validation Top-1 | 39.153867% |
| GN-SP-MTP mean held-out Top-1 | 39.474504% |
| NTP mean held-out Top-1 | 39.478839% |
| Standard MTP mean held-out Top-1 | 39.165003% |
| GN-SP-MTP vs Standard MTP test accuracy | +0.309501 percentage points |
| Total parameters saved vs Standard MTP | 23.31% |
| Auxiliary parameters saved | 98.47% |
| Peak training allocated memory saved | 18.85% |
| Unit tests passed | 28 |
| Final checkpoint test evaluations | 12 |
| Final report artifacts | 12 CSV tables, 19 plots in both PNG and SVG |

## 2. Research objective and literature

Our practical goal evolved from improving the Standard MTP primary-head perplexity (the original Phase 1 review objective) to prioritizing next-token Top-1 accuracy against NTP, while monitoring loss, perplexity and resource use. Both outcomes are reported rather than switching metrics after seeing the test results. A higher validation average is not proof of a general improvement.

### 2.1 Papers in our original literature review

The following reading history is grounded in `paper/LITERATURE_REVIEW.md` from the Phase 1 archive. The review recorded partial source verification for papers 1–4, not exhaustive reading or replication. The links below were checked against available publication records for this handover.

| Reference | What it contributed | What we actually used |
|---|---|---|
| [1] Gloeckle et al., 2024 | Multiple prediction offsets and shared vocabulary projection | Direct architectural inspiration for SP-MTP |
| [2] Aynetdinov & Akbik, 2025 | Difficulty of MTP for small models; changing auxiliary supervision during pretraining | Motivation for weight sweeps and adaptive supervision; no discrete curriculum implemented |
| [3] Mehra et al., 2025 | Challenges adapting pretrained NTP representations to future prediction | Motivation to reuse pretrained projection and diagnose auxiliary difficulty |
| [4] Zuhri et al., 2025/2026 | Exact future-token supervision can be difficult; alternative ranking objective | Background motivation only; we retained exact offset targets |
| [5] Multi-Token Prediction Done Right | Soft-MTP reading candidate | Not implemented or relied on for experimental conclusions |
| [6] Du et al., 2018 | Gradient similarity for auxiliary-task usefulness | Motivation for cosine/conflict diagnostics |
| [7] Chen et al., 2018 | Adaptive balancing using gradient magnitudes | Related work supporting our norm-based approach; not a reproduction of GradNorm |

**[1] Better & Faster Large Language Models via Multi-token Prediction.** Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, Gabriel Synnaeve. ICML 2024. [Publisher](https://proceedings.mlr.press/v235/gloeckle24a.html) · [arXiv](https://arxiv.org/abs/2404.19737). The paper uses a common trunk, separate future-prediction transformations and a common vocabulary mapping. We adapted this design to a two-head GPT-2 fine-tuning experiment with a lightweight linear transformation, not their full transformer-head or memory-efficient implementation. Their large-model coding and decoding results are not our results.

**[2] Pre-Training Curriculum for Multi-Token Prediction in Language Models.** Ansar Aynetdinov and Alan Akbik. ACL 2025. [ACL Anthology](https://aclanthology.org/2025.acl-long.1243/) · [arXiv](https://arxiv.org/abs/2505.22757). Forward and reverse curricula change active future prediction offsets over training. This motivates our investigation of auxiliary influence; we did not implement those schedules, nor the continuous ramp proposed in our Phase 1 notes. Our final weight depends on measured gradient magnitudes, not a predetermined schedule.

**[3] On multi-token prediction for efficient LLM inference.** Somesh Mehra, Javier Alonso Garcia, Lukas Mauch (2025). [arXiv](https://arxiv.org/abs/2502.09419). The work investigates future prediction using pretrained NTP models, including marginalization and joint adaptation. It motivates our hypothesis that a randomly initialized future vocabulary head may be poorly matched to pretrained features. We did not implement marginalization or reproduce their inference experiments.

**[4] Predicting the Order of Upcoming Tokens Improves Language Modeling.** Zayd Muhammad Kawakibi Zuhri, Erland Hilman Fuadi, Alham Fikri Aji. Preprint 2025, ICML 2026. [arXiv](https://arxiv.org/abs/2508.19228) · [Publisher](https://proceedings.mlr.press/v306/zuhri26a.html). Their token-order objective offers an alternative to hard exact-offset predictions. We used this as context for why auxiliary supervision may be difficult; our model still predicts the exact token at offset two with cross-entropy.

**[5] Multi-Token Prediction Done Right.** [arXiv candidate](https://arxiv.org/abs/2610.38331) · [Paper index](https://huggingface.co/papers/2610.38331). The original review marked this as unverified. A public paper index is now discoverable, and a PDF filename exists in the archive, but we have not verified the complete methodology for this handover. No Soft-MTP targets, distillation or paper-specific results were used in our experiments. Do not cite it as a direct source of our algorithm.

**[6] Adapting Auxiliary Losses Using Gradient Similarity.** Yunshu Du et al. (2018). [arXiv](https://arxiv.org/abs/1812.02224). This motivates using gradient direction to assess whether an auxiliary objective may interfere with the primary task. We measured cosine similarity and negative-cosine frequency. Our final algorithm does not gate the loss using cosine similarity.

**[7] GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks.** Zhao Chen, Vijay Badrinarayanan, Chen-Yu Lee, Andrew Rabinovich. ICML 2018. [Publisher](https://proceedings.mlr.press/v80/chen18a.html) · [arXiv](https://arxiv.org/abs/1711.02257). Relevant supporting reference for gradient magnitude balancing and comparison with static weights. Added as related work in this handover; the experimental record does not establish that the team read it before implementation. Our method fixes the primary weight to one and uses a detached ratio at the hidden state; it does not learn task weights using the original GradNorm objective or relative training rates.

**Research attribution:** shared vocabulary projection and gradient-based balancing are existing ideas. Our contribution is a lightweight project-specific combination and controlled evaluation, not a claim to invent MTP, GradNorm or a globally novel algorithm.

## 3. Step 1 — Preserve Phase 1 and establish fair controls

We created `D:\Project\MTP-Phase2` separately from `D:\Project\MTP-Project` and reused the original virtual environment. Phase 1 code and experimental results were preserved. We did not train from scratch. Every full run starts with the same local pretrained GPT-2 weights and a fresh optimizer; the auxiliary initialization policy depends on the architecture.

| Setting | Value |
|---|---|
| Backbone | GPT-2 Small, 124,439,808 parameters in our implementation |
| Hidden dimension / vocabulary | 768 / 50,257 |
| Dataset | WikiText-2, official train/validation/test splits |
| Tokenizer | GPT-2 BPE, local pretrained tokenizer |
| Sequence length / stride | 128 / 128 |
| Maximum prediction offset in prepared data | 2 |
| Microbatch size | 2 sequences |
| Gradient accumulation | 8 microbatches (effective batch 16, except final partial group) |
| Optimizer | AdamW |
| Learning rate | 0.00005 |
| Weight decay | 0.01 |
| Gradient clipping | max norm 1.0 |
| Precision | BF16 autocast |
| Fine-tuning | All model parameters trainable |
| Full run budget | 1 epoch, 1,174 optimizer updates, 2,403,584 input tokens |
| Validation / held-out test tokens | 248,448 / 284,544 per run |
| Random seeds | 42, 123, 2026 |
| Hardware | NVIDIA RTX 4060 Laptop GPU, 8 GB VRAM |
| Environment | Python 3.13.5, PyTorch 2.14.1+cu126, CUDA 12.6 (reported logs) |

### How inputs and targets work

A prepared row contains 130 tokens (128 context tokens plus two future targets). For a toy context length of four, a row `[A,B,C,D,E,F]` produces:

```text
Input:       A B C D
Head 1:      B C D E
Head 2:      C D E F
```

There is **one input sequence**, not two separate input sequences. NTP uses head 1; MTP uses both target offsets. Both consume the same prepared rows and context length, preserving matching data exposure. The causal attention mechanism prevents seeing future inputs at each position; the labels are supervision only. Invalid target positions use `-100`, excluded from the loss and metrics. The current fixed-length preprocessing drops incomplete rows and uses all-one input attention masks. Causal masking and padding/target masking serve different purposes.

### Metrics

- Cross-entropy: average negative log-probability assigned to the correct valid target.
- Perplexity: `exp(mean cross-entropy)`; lower is better.
- Top-1: correct argmax predictions / valid tokens.
- Top-5: correct token among five highest logits / valid tokens.
- Parameter count: trainable architecture size (all parameters trainable here).
- Training throughput: input tokens / synchronized training time.
- Evaluation throughput: evaluated tokens / elapsed evaluation time, including metric calculation and auxiliary forward passes where applicable. **Not autoregressive generation speed.**
- GPU memory: peak allocated MiB, not total system memory or reserved memory.

## 4. Step 2 — Understand the baseline problem

Let `h_t` be GPT-2's final hidden representation at position t and `W` its pretrained vocabulary projection. The original models are:

```text
Base NTP:       h_t -> W -> logits for x[t+1]
Standard MTP:   h_t -> W -> logits for x[t+1]
                h_t -> U -> logits for x[t+2]  (new random vocabulary matrix)
```

Each head loss is mean masked cross-entropy. NTP uses `L1`. Standard MTP uses `L1 + 0.5 * L2` (unnormalized weighted sum). The auxiliary matrix U has 50,257 × 768 = 38,597,376 parameters and no bias. It is initialized randomly (normal std 0.02). That increases total parameters by roughly 31.02% over NTP.

| Phase 1 seed 42, one epoch | NTP | Standard MTP |
|---|---:|---:|
| Parameters | 124,439,808 | 163,037,184 |
| Validation accuracy (%) | 39.133742 | 38.841126 |
| Validation loss | 3.385965 | 3.426681 |
| Validation PPL | 29.546492 | 30.774332 |
| Original training time (s) | 628.68 | 721.43 |
| Peak memory (MiB) | 2560.12 | 3301.78 |

The Phase 2 baseline reruns reproduced the seed-42 predictive metrics, but wall-clock times differed. We use the Phase 2 reruns for final timing comparisons. Hypotheses: the auxiliary objective may be difficult, its gradients may interfere with next-token learning, and a large randomly initialized head may impose unnecessary overhead. These hypotheses motivated experiments; they were not assumed to be proven.

## 5. Step 3 — Implement Shared Projection MTP

Files changed: `src/models/improved_mtp.py`, `src/models/factory.py`, `src/training/losses.py`, `configs/improved_mtp.yaml`. New tests: `tests/test_improved_mtp.py`.

Instead of learning U, use a hidden transformation A and the same pretrained W:

```text
                           GPT-2 trunk
                                |
                          h: [B,T,768]
                           /          \\
                    identity       A(h), 768 x 768
                         |             |
                         +-- shared W -+
                         |             |
                       t+1            t+2
                         |             |
                        L1            L2
                           L1 + lambda L2
```

Mathematically `z1 = W h`, `z2 = W A h`, where A is initialized to the identity matrix. Both heads initially yield identical logits, but their targets differ, so their gradients and subsequent representations differ. A has 768² = 589,824 trainable parameters; there is no extra vocabulary matrix. W remains trainable and shared (including GPT-2's tied embedding weights).

The model returns stacked logits `[B,2,T,V]`, whereas NTP returns `[B,T,V]`. The trainer computes each head's loss and sums using configured weights. Evaluation selects only head 1. We did not reduce the number of vocabulary projections computed per forward pass, and stacked logits still consume memory.

| Model | Total parameters | Extra auxiliary parameters |
|---|---:|---:|
| NTP | 124,439,808 | 0 |
| Standard MTP | 163,037,184 | 38,597,376 |
| SP-MTP | 125,029,632 | 589,824 |
| GN-SP-MTP | 125,029,632 | 589,824 |

SP-MTP saves 38,007,552 total parameters (23.31% vs Standard MTP) and 98.47% of auxiliary parameters, while adding only 0.474% to NTP. Seven new model tests checked shapes, parameter counts, identity initialization, initial logits equivalence, auxiliary gradient flow, isolation of the future transformation from the main loss, and causality. All 18 tests at this stage passed.

## 6. Step 4 — Initial 20-step pilots and static weight sweep

Purpose: detect promising auxiliary weights cheaply. Seed 42, 20 updates, 40,960 training input tokens and 12,800 validation tokens (50 batches). Lower coefficients protect the primary objective, but may reduce the usefulness of future supervision.

| Model / auxiliary coefficient | Accuracy (%) | Loss | PPL | Training s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| NTP | 38.1797 | 3.498004 | 33.0494 | 11.40 | 2560.12 |
| Standard MTP 0.50 | 35.6641 | 3.711002 | 40.8948 | 12.52 | 3301.78 |
| SP-MTP 0.50 | 35.8672 | 3.690704 | 40.0731 | 8.37 | 2644.15 |
| SP-MTP 0.30 | 36.8906 | 3.606020 | 36.8192 | 14.25 | 2644.15 |
| SP-MTP 0.10 | 37.8984 | 3.526482 | 34.0041 | 8.06 | 2644.15 |
| SP-MTP 0.05 | 37.8359 | 3.509079 | 33.4175 | 18.67 | 2644.15 |
| SP-MTP 0.01 | 38.1328 | 3.494931 | 32.9480 | 8.19 | 2644.15 |

The 0.01 coefficient came closest to NTP in accuracy and slightly improved PPL in this small pilot. The timing variation was large. These runs used a different validation subset from later experiments, so their absolute scores should not be compared as a learning curve. The pretrained score on this subset was 32.828125% accuracy, loss 3.921884, PPL 50.495472.

## 7. Step 5 — Extended pilots (200 updates)

We increased the budget to 200 updates, 409,600 training input tokens and the complete validation split (248,448 tokens). All runs used seed 42. The full-validation pretrained reference was 30.297688% accuracy, loss 4.124363 and PPL 61.828394.

| Model | Accuracy (%) | Loss | PPL | Training s |
|---|---:|---:|---:|---:|
| NTP | 38.110993 | 3.474209 | 32.272295 | 112.29 |
| Standard MTP | 37.316863 | 3.585911 | 36.086229 | 91.51 |
| SP-MTP 0.50 | 37.447273 | 3.553399 | 34.931865 | 81.40 |
| SP-MTP 0.10 | 38.077586 | 3.481176 | 32.497927 | 82.59 |
| SP-MTP 0.01 | 38.106968 | 3.474417 | 32.278989 | 82.07 |

SP-MTP 0.01 was only ten correct predictions behind NTP on the full validation split. This justified full-epoch experiments. It did not establish a genuine accuracy advantage.

## 8. Step 6 — Diagnose gradient interference

We created `scripts/analyze_gradients.py`. It separately computes the gradients of L1 and L2 with respect to all shared pretrained parameters (124,439,808, including the tied vocabulary projection). It measures 32 sampled training microbatches per condition, with the model in evaluation mode to disable dropout. Conditions: before training and after 200 updates for Standard MTP and SP-MTP with weight 0.50.

For vectors g1 and g2:

```text
cosine = dot(g1,g2) / (norm(g1)*norm(g2))
conflict rate = percentage of sampled batches with cosine < 0
norm ratio = norm(g2)/norm(g1)
weighted ratio = lambda * norm(g2)/norm(g1)
```

Positive cosine indicates aligned directions locally; negative cosine indicates opposing components. This is a diagnostic, not proof of causation or a measurement of the final AdamW update.

| Condition | Mean cosine | Min | Max | Conflict % | Main norm | Aux norm | Mean ratio | Weighted ratio (0.5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard initial | 0.001784 | -0.098099 | 0.037267 | 40.625 | 18.0394 | 43.4235 | 2.4169 | 1.2084 |
| Standard trained | -0.095957 | -0.230483 | -0.010959 | 100 | 4.2579 | 2.4843 | 0.5835 | 0.2917 |
| Shared initial | 0.713271 | 0.552962 | 0.896702 | 0 | 18.0394 | 24.8533 | 1.3842 | 0.6921 |
| Shared trained | 0.676231 | 0.421452 | 0.818562 | 0 | 8.7258 | 9.4727 | 1.0889 | 0.5445 |

Initial auxiliary loss was approximately 21.3769 for Standard MTP and 9.1751 for SP-MTP; after 200 updates it was 7.3368 and 5.7810 respectively on these diagnostic batches. The shared architecture showed more aligned gradients in the sampled conditions. However, a positive global cosine does not guarantee higher accuracy, and these measurements do not characterize every layer, batch or optimizer update. Mean ratios are averages of per-batch ratios, not necessarily the ratio of the reported mean norms.

## 9. Step 7 — Full-epoch static experiments

Seed 42, one epoch, 1,174 updates:

| Model | Accuracy (%) | Loss | PPL | Training s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| NTP | 39.133742 | 3.385965 | 29.546492 | 412.88 | 2560.12 |
| Standard MTP | 38.841126 | 3.426681 | 30.774332 | 535.65 | 3301.78 |
| SP-MTP 0.50 | 38.732049 | 3.434113 | 31.003894 | 493.11 | 2644.15 |
| SP-MTP 0.10 | 39.063305 | 3.389845 | 29.661351 | 532.53 | 2644.15 |
| SP-MTP 0.01 | 39.160710 | 3.385565 | 29.534676 | 482.52 | 2644.15 |

SP-MTP 0.01 exceeded NTP by 0.026967 pp (67 predictions), but SP-MTP 0.50 actually underperformed Standard MTP after a full epoch. This shows that sharing projection alone is not sufficient to guarantee better accuracy. We therefore repeated NTP, Standard MTP and SP-MTP 0.01 with seeds 123 and 2026.

| Model | Mean validation accuracy (%) | SD (pp) | Mean PPL |
|---|---:|---:|---:|
| NTP | 39.153867 | 0.087880 | 29.575859 |
| Standard MTP | 38.848102 | 0.057073 | 30.758675 |
| SP-MTP 0.01 | 39.146756 | 0.063152 | 29.567257 |

Static SP-MTP beat Standard MTP in all three seeds but fell 0.007111 pp below NTP on average (one win, one tie, one loss). This motivated adaptive weighting rather than claiming victory based on seed 42.

## 10. Step 8 — Implement GN-SP-MTP

The motivation is that a fixed scalar loss coefficient does not directly control how strongly the auxiliary task influences shared representations. We retained the SP-MTP architecture and introduced an optional adaptive training objective.

For each training microbatch:

```text
g1_h = dL1/dh
g2_h = dL2/dh
lambda = clamp(rho * ||g1_h|| / (||g2_h|| + epsilon), 0, lambda_max)
L = L1 + detach(lambda) * L2
```

Final values: `rho=0.01`, `lambda_max=0.5`, `epsilon=1e-8`.

Why use hidden-state gradients? Computing separate gradients across the full pretrained network twice per microbatch is expensive. The shared hidden tensor has only 2 × 128 × 768 = 196,608 elements in a normal microbatch. We measure its two gradients using `torch.autograd.grad` with `retain_graph=True` and `create_graph=False`, detach and cast gradients to FP32 for norm calculation, then perform ordinary backward on the weighted loss. This avoids second-order derivatives and separate full-backbone backward passes for the diagnostic. There is still extra head backward computation.

The auxiliary-to-primary norm ratio at h is bounded by rho up to numerical effects when norms are nonzero. This does **not** bound the ratio across all shared parameters, tied embedding gradients, accumulated microbatches, or AdamW updates. Cosine similarity is logged but not used in the weight formula.

### Implementation details

- `src/models/improved_mtp.py`: optional `return_hidden_states=True`; default remains logits only.
- `src/training/adaptive_loss.py`: adaptive weight, two head losses, gradient norms, cosine and weighted norm ratio.
- `src/training/trainer.py`: optional `training.adaptive_loss.enabled`; ordinary NTP and static MTP keep their original loss path. Logs adaptive statistics, preserves gradient accumulation, clipping and optimizer behavior.
- `configs/phase2/adaptive/`: isolated pilot and full-run configurations.
- `tests/test_adaptive_loss.py`: seven tests for ratio, cap, zero norms, detached weight, gradient flow and invalid hyperparameter.
- No extra trainable parameters or architecture changes to the baselines.

### Verification and debugging

The first test run failed because the test file contained a duplicated pasted fragment (`)import pytest`). The initial GPU smoke test also used system Python instead of the CUDA virtual environment. We replaced the malformed test file, activated the original `.venv`, verified CUDA and BF16, and passed all 25 tests. Neither failure was an experimental model result.

The five-step GPU smoke test (10,240 training and 2,560 validation tokens) used rho=0.05. Mean weight was 0.040246325, actual mean ratio 0.049999996, peak memory 2679.53 MiB. This verified functionality, not generalization.

## 11. Step 9 — Adaptive pilots and matched static control

All runs below use 200 updates and seed 42, with complete validation data.

| Target rho | Mean lambda | Actual mean ratio | Mean hidden cosine | Accuracy (%) | Loss | PPL | Time s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.008253782 | 0.010000 | -0.005541 | 38.152450 | 3.473864 | 32.261164 | 100.48 |
| 0.05 | 0.041480686 | 0.050000 | -0.008746 | 38.100528 | 3.474810 | 32.291700 | 139.29 |
| 0.10 | 0.083396441 | 0.100000 | -0.012171 | 38.078391 | 3.478729 | 32.418482 | 95.46 |

All adaptive runs used 125,029,632 parameters and 2679.53 MiB peak allocated memory. The strongest pilot was rho=0.01, beating NTP by 0.041457 pp (103 correct predictions). Its mean coefficient was smaller than the earlier static 0.01, so we tested a constant coefficient equal to the measured mean, 0.008253782474494074.

| 200-step matched experiment | Accuracy (%) | Loss | PPL | Time s |
|---|---:|---:|---:|---:|
| Adaptive rho 0.01 | 38.152450 | 3.473864 | 32.261164 | 100.48 |
| Matched static 0.008253782 | 38.127495 | 3.473961 | 32.264304 | 83.47 |
| NTP | 38.110993 | 3.474209 | 32.272295 | 112.29 |
| Static SP-MTP 0.01 | 38.106968 | 3.474417 | 32.278989 | 82.07 |

Adaptive won by 62 correct predictions over matched static. This is limited single-seed evidence, not proof that adaptation is better. The hidden-state cosine measurements above are not directly comparable to Section 8's full-parameter, dropout-disabled measurements.

## 12. Step 10 — Full-epoch adaptive experiment and ablation

We trained rho=0.01 for a full epoch on seed 42, observed mean lambda=0.008474556711441966, and trained a separate static control at that exact weight.

| Full-epoch seed 42 | Accuracy (%) | Loss | PPL | Training s |
|---|---:|---:|---:|---:|
| SP-MTP 0.01 | 39.160710 | 3.385565 | 29.534676 | 482.52 |
| GN-SP-MTP | 39.150245 | 3.385687 | 29.538269 | 554.50 |
| Matched static 0.008474557 | 39.139377 | 3.385609 | 29.535975 | 512.79 |
| NTP | 39.133742 | 3.385965 | 29.546492 | 412.88 |
| Standard MTP | 38.841126 | 3.426681 | 30.774332 | 535.65 |

Adaptive exceeded matched static by 0.010867 pp (27 tokens), but had slightly worse loss/PPL, and ordinary SP-MTP 0.01 was stronger on all three predictive metrics in this seed. This is a negative/mixed ablation result that must be retained.

We repeated adaptive training with seeds 123 and 2026. Mean weight and ratio were stable:

| Seed | Mean lambda | Mean weighted hidden gradient ratio | Mean hidden cosine |
|---|---:|---:|---:|
| 42 | 0.008474557 | 0.009999999 | -0.000969 |
| 123 | 0.008473811 | 0.009999999 | -0.000946 |
| 2026 | 0.008474468 | 0.009999999 | -0.001026 |

## 13. Step 11 — Final validation and training results

### Validation accuracy by seed (%)

| Seed | NTP | Standard MTP | SP-MTP | GN-SP-MTP |
|---|---:|---:|---:|---:|
| 42 | 39.133742 | 38.841126 | 39.160710 | 39.150245 |
| 123 | 39.250064 | 38.908343 | 39.201765 | 39.228329 |
| 2026 | 39.077795 | 38.794838 | 39.077795 | 39.089065 |

### Mean ± sample standard deviation (n=3)

| Metric | NTP | Standard MTP | SP-MTP | GN-SP-MTP |
|---|---:|---:|---:|---:|
| Top-1 (%) | 39.153867 ± 0.087880 | 38.848102 ± 0.057073 | 39.146756 ± 0.063152 | 39.155880 ± 0.069803 |
| Loss | 3.386958 ± 0.000864 | 3.426169 ± 0.002976 | 3.386667 ± 0.001032 | 3.386801 ± 0.000974 |
| PPL | 29.575859 ± 0.025535 | 30.758675 ± 0.091489 | 29.567257 ± 0.030507 | 29.571204 ± 0.028802 |
| Training time (s) | 417.734 ± 10.332 | 542.052 ± 7.866 | 490.922 ± 9.933 | 563.331 ± 23.122 |
| Training tokens/s | 5756.174 ± 140.469 | 4434.853 ± 63.980 | 4897.387 ± 98.387 | 4271.440 ± 171.915 |
| Peak allocated MiB | 2560.118 | 3301.778 | 2644.153 | 2679.525 |

GN-SP-MTP was selected before test evaluation because its mean validation Top-1 was numerically highest. Its advantage over NTP was +0.002012 pp, roughly five predictions per validation run, with paired SD 0.020732 pp (two wins, one loss). This is not statistically reliable superiority. SP-MTP was simpler, faster, and had slightly better average PPL.

## 14. Step 12 — Final evaluator and held-out test

We added Top-5 accuracy, exact correct token counts, evaluation time, throughput and GPU memory. Files changed: `src/evaluation/metrics.py`, `scripts/evaluate.py`. Three new tests in `tests/test_evaluation_metrics.py` verified Top-5 calculation, masking and metric accumulation. All 28 tests passed. Independent validation of GN-SP-MTP seed 42 exactly reproduced the original loss, PPL and Top-1 accuracy (3.3856866736, 29.5382689020, 39.1502447192%). Top-5 was 60.735848%.

We then evaluated all 12 existing checkpoints on the held-out test split. No model was updated during evaluation. The evaluator uses inference mode, disables dropout and selects the primary head for both logits and targets. Each run processed 284,544 valid tokens and used the checkpoint at step 1,174. We did not tune models using these test results.

### Test Top-1 and Top-5 by seed (%)

| Model | Seed | Top-1 | Top-5 | Loss | PPL | Correct Top-1 tokens |
|---|---:|---:|---:|---:|---:|---:|
| NTP | 42 | 39.458924 | 60.795870 | 3.373057 | 29.167565 | 112278 |
| NTP | 123 | 39.485282 | 60.800790 | 3.375816 | 29.248144 | 112353 |
| NTP | 2026 | 39.492311 | 60.741748 | 3.374553 | 29.211237 | 112373 |
| Standard MTP | 42 | 39.155631 | 60.425453 | 3.411326 | 30.305406 | 111415 |
| Standard MTP | 123 | 39.163363 | 60.387849 | 3.411698 | 30.316664 | 111437 |
| Standard MTP | 2026 | 39.176015 | 60.312289 | 3.415307 | 30.426285 | 111473 |
| SP-MTP | 42 | 39.451192 | 60.793058 | 3.372566 | 29.153233 | 112256 |
| SP-MTP | 123 | 39.469467 | 60.823985 | 3.375417 | 29.236478 | 112308 |
| SP-MTP | 2026 | 39.470873 | 60.741397 | 3.374502 | 29.209746 | 112312 |
| GN-SP-MTP | 42 | 39.473333 | 60.802547 | 3.372626 | 29.154993 | 112319 |
| GN-SP-MTP | 123 | 39.491608 | 60.807116 | 3.375765 | 29.246651 | 112371 |
| GN-SP-MTP | 2026 | 39.458572 | 60.758617 | 3.374557 | 29.211354 | 112277 |

### Final held-out results: mean ± sample SD

| Metric | NTP | Standard MTP | SP-MTP | GN-SP-MTP |
|---|---:|---:|---:|---:|
| Top-1 (%) | 39.478839 ± 0.017601 | 39.165003 ± 0.010290 | 39.463844 ± 0.010979 | 39.474504 ± 0.016549 |
| Top-5 (%) | 60.779469 ± 0.032760 | 60.375197 ± 0.057633 | 60.786147 ± 0.041726 | 60.789427 ± 0.026779 |
| Loss | 3.374476 ± 0.001381 | 3.412777 ± 0.002199 | 3.374162 ± 0.001456 | 3.374316 ± 0.001583 |
| PPL | 29.208982 ± 0.040337 | 30.349452 ± 0.066778 | 29.199819 ± 0.042501 | 29.204333 ± 0.046231 |
| Eval time (s) | 13.711 ± 0.907 | 17.489 ± 0.347 | 17.531 ± 0.354 | 17.579 ± 0.331 |
| Eval tokens/s | 20815.580 ± 1415.811 | 16274.064 ± 320.373 | 16235.486 ± 330.779 | 16190.387 ± 301.432 |
| Peak allocated MiB | 608.719 | 805.798 | 660.048 | 660.048 |

### Paired accuracy differences (percentage points)

| Split | Candidate vs baseline | Seed 42 | Seed 123 | Seed 2026 | Mean | SD | W/T/L |
|---|---|---:|---:|---:|---:|---:|---|
| Validation | SP vs NTP | +0.026967 | -0.048300 | 0 | -0.007111 | 0.038134 | 1/1/1 |
| Validation | GN vs NTP | +0.016502 | -0.021735 | +0.011270 | +0.002012 | 0.020732 | 2/0/1 |
| Validation | SP vs Standard | +0.319584 | +0.293422 | +0.282957 | +0.298654 | 0.018866 | 3/0/0 |
| Validation | GN vs Standard | +0.309119 | +0.319986 | +0.294227 | +0.307777 | 0.012932 | 3/0/0 |
| Test | SP vs NTP | -0.007732 | -0.015815 | -0.021438 | -0.014995 | 0.006890 | 0/0/3 |
| Test | GN vs NTP | +0.014409 | +0.006326 | -0.033738 | -0.004334 | 0.025783 | 2/0/1 |
| Test | SP vs Standard | +0.295561 | +0.306104 | +0.294858 | +0.298841 | 0.006300 | 3/0/0 |
| Test | GN vs Standard | +0.317701 | +0.328244 | +0.282557 | +0.309501 | 0.023922 | 3/0/0 |

GN-SP-MTP is about 12.3 correct predictions per test run behind NTP on average, despite winning two seeds. It improves mean Top-5 by 0.009957 pp and reduces PPL by about 0.016% relative to NTP. Relative to Standard MTP, it improves Top-1 by 0.309501 pp, Top-5 by 0.414230 pp, PPL by 3.77% and loss by 1.13%, while using 18.85% less peak training allocated memory and 18.09% less evaluation allocated memory. It takes about 3.93% more training time than Standard MTP and 34.85% more than NTP. SP-MTP has a better efficiency tradeoff, with 9.43% lower mean training time than Standard MTP.

A percentage point is the absolute difference between percentages, not a relative percentage change. We report sample SD across independent training seeds, not a confidence interval or token-level statistical significance test.

## 15. Step 13 — Generate research tables and plots

`python -m scripts.generate_final_report` completed successfully. It reads saved result files, not model checkpoints, and does not train or evaluate models. Outputs:

- `results/metrics/phase2/final_report/FINAL_RESULTS.md`
- CSVs: `main_results`, `validation_summary`, `test_summary`, `training_efficiency`, `evaluation_efficiency`, `architecture_comparison`, `individual_seed_results`, `paired_differences`, `full_epoch_ablation`, `pilot_ablation`, `gradient_analysis`, `adaptive_statistics`.
- `results/figures/phase2/final/`: the following 19 figures, each PNG and SVG:

| No. | Figure |
|---|---|
| 01–05 | Validation Top-1, test Top-1, test Top-5, test perplexity, test loss |
| 06–07 | Total and auxiliary parameters |
| 08–10 | Training memory, time and throughput |
| 11–12 | Evaluation memory and throughput |
| 13–14 | Paired validation and test accuracy differences |
| 15 | Static auxiliary weight sensitivity |
| 16–17 | Gradient cosine and conflict rate |
| 18 | Full-epoch ablation |
| 19 | Adaptive ratio sensitivity |

Plots use mean ± sample SD where applicable. Paired differences show small effects more clearly than zero-origin bars. The gradient and ablation figures use the seed-42 diagnostic conditions, not three-seed estimates. The architecture diagram in Section 5 is explanatory; a publication-ready graphical version is still pending. The generated Markdown report prints `nan` for some unavailable adaptive-only statistics; these mean not applicable, not failed training or a measured NaN loss.

## 16. Reproduction and file map

Run from the Phase 2 root in PowerShell:

```powershell
cd D:\Project\MTP-Phase2
& "D:\Project\MTP-Project\.venv\Scripts\Activate.ps1"
python -m scripts.check_gpu
python -m pytest tests -v
```

The main experiment configurations are in `configs/phase2/full_epoch/` and `configs/phase2/adaptive/`. Examples (do not rerun unnecessarily; the same output path may overwrite results):

```powershell
# Static shared projection, seed 42, full epoch
python -m scripts.train --config configs/phase2/full_epoch/sp_mtp_001.yaml
# Adaptive candidate, seed 42, full epoch
python -m scripts.train --config configs/phase2/adaptive/full_gn_sp_mtp_001.yaml
# Adaptive candidate, seed 123
python -m scripts.train --config configs/phase2/adaptive/full_gn_sp_mtp_001_seed_123.yaml
# Extended pilot only
python -m scripts.train --config configs/phase2/adaptive/gn_sp_mtp_001.yaml --pilot
# Evaluate an existing checkpoint
python -m scripts.evaluate --config configs/phase2/adaptive/full_gn_sp_mtp_001.yaml --checkpoint checkpoints/phase2/adaptive_full/gn_sp_mtp_001/seed_42/full/epoch_1.pt --split test
# Regenerate numerical report from existing metrics
python -m scripts.generate_final_report
```

| Location | Purpose |
|---|---|
| `src/models/base_ntp.py` | Pretrained NTP wrapper |
| `src/models/standard_mtp.py` | Independent future vocabulary projection |
| `src/models/improved_mtp.py` | Shared projection and optional hidden-state return |
| `src/models/factory.py` | Construct architecture from configuration |
| `src/training/losses.py` | Masked per-head cross-entropy, static weights |
| `src/training/adaptive_loss.py` | Detached adaptive coefficient |
| `src/training/trainer.py` | Train, accumulate gradients, log and save checkpoints |
| `src/data/` | Shared preprocessing and shifted targets |
| `src/evaluation/` | Primary-head evaluation and metrics |
| `scripts/analyze_gradients.py` | Gradient diagnostics |
| `scripts/generate_final_report.py` | Tables and plots |
| `results/metrics/phase2/extended_pilot/` | Static 200-step runs |
| `results/metrics/phase2/full_epoch/` | Static and baseline full runs |
| `results/metrics/phase2/adaptive/` | Adaptive smoke/pilot and matched pilot |
| `results/metrics/phase2/adaptive_full/` | Adaptive full runs and matched full control |
| `results/metrics/phase2/gradient_analysis/` | Per-batch CSV and diagnostic summaries |
| `results/metrics/phase2/final_candidate_summary.json` | Full validation/training summaries |
| `results/metrics/phase2/final_test/test_summary.json` | Test aggregate and individual runs |
| `results/metrics/phase2/final_test/test_runs.csv` | Test per-run table |
| `results/metrics/phase2/final_report/` | Final generated tables and Markdown report |
| `results/figures/phase2/final/` | Final numerical figures |
| `paper/LITERATURE_REVIEW.md` | Original Phase 1 literature review |

For static/baseline checkpoints the path pattern is `checkpoints/phase2/full_epoch/<model>/seed_<seed>/full/epoch_1.pt`. For adaptive it is `checkpoints/phase2/adaptive_full/gn_sp_mtp_001/seed_<seed>/full/epoch_1.pt`. Corresponding independent evaluation JSONs are saved below the respective metrics directory at `independent_evaluation/full/epoch_1/test.json`. Config snapshots accompany training result JSONs. For other static seeds, use `configs/phase2/full_epoch/seed_<seed>/<model>.yaml`.

## 17. What we can and cannot claim

**Supported:** under the tested GPT-2/WikiText-2 setup, SP-MTP and GN-SP-MTP improved Standard MTP primary-head accuracy in all three seeds and substantially reduced parameter and peak memory overhead. Low auxiliary weights helped compared with larger tested weights. Gradient diagnostics showed improved global alignment in the sampled shared-projection conditions. The adaptive mechanism achieved its target hidden-gradient magnitude ratio.

**Not supported:** reliable superiority over NTP, a causal explanation of every accuracy change by gradient conflict, a consistent benefit of adaptive weighting over a matched static coefficient, generalization to larger models or other datasets, or faster autoregressive generation. GN-SP-MTP did not beat NTP's mean test Top-1. We did not perform an equivalence or non-inferiority test; “comparable” is a descriptive statement about the observed numbers.

### Limitations

- One dataset, one pretrained model size, one training epoch, three seeds.
- Validation-based exploration and selection mean the small validation advantage may reflect selection noise.
- The architecture and its identity initialization are bundled; no separate identity-initialization control or Standard MTP at the same tiny weight was run. Therefore we cannot isolate every component's accuracy effect.
- Matched static controls were run only on seed 42. Matching average weights does not match the complete optimization trajectory.
- Gradient analysis uses only 32 microbatches per condition, evaluation mode and global pretrained parameter gradients. Adaptive training uses hidden-state gradients with dropout enabled. These are distinct measurements.
- We did not measure auxiliary-head held-out accuracy or speculative decoding acceptance in the final evaluation.
- Runtime depends on hardware state; repeated seeds are not a dedicated controlled timing benchmark.
- Top-5 and evaluation speed were added after training; only the final candidate's independent validation was rechecked with them, so no all-model validation Top-5 comparison is claimed.
- Exact same dropout realizations across architectures were not verified, even though seeds and data-order policies were matched.
- Some early pilot and diagnostic values above are rounded transcriptions of earlier experimental logs; use the original JSON/CSV files for exact values.

## 18. Completion and next work

Phase 2 numerical experiments and reporting are complete. Do not change the chosen model using the held-out test results. No bonus experiment is included in this document. Remaining deliverables: publication-ready architecture diagram, repository organization and `.gitignore` (previously empty), README/reproducibility update, IEEE paper, presentation/live demonstration, and optional independent inference optimization. Keep all negative results and checkpoint/config provenance; do not upload large checkpoints or pretrained weights unintentionally.

### Final conclusion for the team

Our original problem was not that MTP could never work; it was that our naive auxiliary head introduced substantial overhead and degraded the primary task. Shared projection provided a parameter-efficient way to reuse pretrained features, and reducing auxiliary influence recovered much of the accuracy gap. Adaptive normalization successfully controlled gradient magnitude and yielded the highest mean validation Top-1, but the held-out results show essentially similar predictive quality to NTP at additional computational cost. The strongest demonstrated result is improvement over Standard MTP, with meaningful reductions in parameters and memory. This is the conclusion to defend in the paper and oral presentation.

## 19. Evidence and disclosure

This handover is based on the project's Phase 1 `LITERATURE_REVIEW.md`, prior Phase 2 terminal transcripts, the final validation and test summaries pasted from the local project, and the successful final report generation log. Publication links were checked using public bibliographic sources. It is not an independent rerun of the experiments; the complete Phase 2 source tree and raw metrics files were not mounted for this document. Earlier diagnostic/pilot figures are retained at the precision available in the conversation. AI assistance was used to discuss literature, develop scripts, analyze logs and draft this guide; the team should review and disclose that assistance according to the course rules.
