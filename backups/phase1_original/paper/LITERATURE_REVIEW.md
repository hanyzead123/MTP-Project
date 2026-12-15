# Literature Review: Multi-Token Prediction

AIE417 / AIE418 — Phase 1 | Research notes | 27 November 2026

## Scope and reading status

This review examines the five requested references. Papers 1–4 were verified against their arXiv abstracts and accessible portions of their full texts, not exhaustively reviewed. Paper 5 could not be retrieved from either its abstract or PDF URL; it is an unverified reading candidate, not evidence. Project interpretations and proposed experiments below are distinct from published findings.

## 1. Better & Faster Large Language Models via Multi-token Prediction

Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz and Gabriel Synnaeve (2024). [arXiv v1](https://arxiv.org/abs/2404.19737v1) · [PDF](https://arxiv.org/pdf/2404.19737). See Sections 2–3.

### Problem and method

The authors investigate whether predicting farther into the future makes language-model training more sample efficient. A common transformer trunk feeds independent transformer-layer prediction heads followed by a shared vocabulary projection. Each head predicts a different offset. A memory-conscious implementation avoids retaining all vocabulary logits simultaneously. At generation time the primary head can work alone, or additional heads can propose tokens for verification.

### Reported findings

The 13B models solve 12% more HumanEval problems and 17% more MBPP problems relative to comparable NTP models. Four-token models achieve up to 3× inference acceleration in the reported setting. Benefits are more pronounced at larger scales.

### Project interpretation and limitations

Our implementation is a simplified variant, not a reproduction: we use pretrained GPT-2, an independent linear auxiliary projection and two heads. The paper's training-efficiency claims cannot be transferred to our implementation, which materializes stacked logits and adds a large vocabulary matrix. Coding benchmark gains are not evidence for a specific WikiText-2 accuracy target. Shared projection is a plausible alternative architecture for our project.

## 2. Pre-Training Curriculum for Multi-Token Prediction in Language Models

Ansar Aynetdinov and Alan Akbik (2025), ACL 2025 Main. [arXiv v1](https://arxiv.org/abs/2505.22757v1) · [Full text](https://arxiv.org/html/2505.22757v1). See Sections 2.2 and 3.

### Problem and method

The authors address the difficulty smaller language models experience with MTP. Their forward curriculum begins with NTP and activates additional prediction offsets at evenly spaced training intervals. The reverse curriculum starts with all offsets and progressively removes them. For a three-head model trained for S steps, the forward schedule uses one, two and then three active heads, each for approximately S/3 steps; the reverse schedule uses three, two and then one.

### Reported findings

The forward curriculum improves primary-head and generated-output performance while preserving self-speculative decoding benefits. The reverse variant achieves stronger primary-head and output performance but loses the decoding benefit.

### Project interpretation and limitations

This motivates controlling auxiliary-task difficulty over time. Our candidate is continuous weighting, rather than discrete head activation. We fine-tune an already pretrained 124M-parameter backbone, so the paper's pretraining results do not establish that either curriculum direction is optimal for us. We should compare a changing weight with fixed weights under the same budget, not merely compare against a single arbitrary fixed weight.

## 3. On multi-token prediction for efficient LLM inference

Somesh Mehra, Javier Alonso Garcia and Lukas Mauch (2025). [arXiv v1](https://arxiv.org/abs/2502.09419v1) · [Full text](https://arxiv.org/html/2502.09419v1). See Sections 2–3 and Appendices A–D.

### Problem and method

The authors study future-token prediction in transformers originally trained for NTP. They derive a baseline using numerical marginalization over intervening tokens. For a two-token offset, a future-token probability can be computed by summing over possible first tokens. They also examine adapting pretrained representations with additional prediction heads and jointly training those heads and the backbone.

### Reported findings

NTP models already exhibit some ability to predict farther ahead through marginalization; performance depends on data and model size. Frozen representations are specialized for the next-token task. Joint adaptation improves prediction but does not fully close the gap to the marginalization baseline.

### Project interpretation and limitations

This is especially pertinent because our auxiliary head is randomly initialized on a pretrained GPT-2 backbone. A representation mismatch is a plausible explanation for difficult initial auxiliary training, not a diagnosis established by our experiments. Numerical marginalization over all 50,257 intermediate vocabulary tokens is impractical as a routine training target on our hardware. The inference-oriented results do not directly establish an improvement in our primary-head validation perplexity.

## 4. Predicting the Order of Upcoming Tokens Improves Language Modeling

Zayd M. K. Zuhri, Erland Hilman Fuadi and Alham Fikri Aji (2025; revised February 2026). [arXiv v2](https://arxiv.org/abs/2508.19228v2) · [Full text](https://arxiv.org/html/2508.19228v2). See Sections 3–5 and 7.

### Problem and method

The authors argue that exact prediction at distant offsets can make an auxiliary task unnecessarily difficult. Token Order Prediction (TOP) instead learns a ranking of upcoming vocabulary items according to their proximity within a future window. A separate unembedding head supplies ranking scores, and its learning-to-rank objective complements the ordinary NTP loss.

### Reported findings

Models of 340M, 1.8B and 7B parameters are compared with NTP, conventional MTP and DeepSeek MTP. TOP performs better overall across nine general NLP benchmarks in the reported experiments. The authors also report gains on math/code evaluations and a synthetic graph-pathfinding task.

### Project interpretation and limitations

TOP suggests that exact offset supervision may not always be the most useful auxiliary signal. However, replacing our second offset-prediction head with ranking alone would no longer clearly satisfy the assignment's MTP requirement. It is best used as motivation for investigating auxiliary difficulty rather than adopted wholesale. Its large pretraining experiments and different benchmarks cannot be directly compared with our validation accuracy.

## 5. Multi-Token Prediction Done Right — verification pending

Requested identifier: [arXiv:2610.38331](https://arxiv.org/abs/2610.38331) · [PDF](https://arxiv.org/pdf/2610.38331).

Both primary-source requests failed. The title is supplied by the project team; authorship, date, Soft-MTP formulation, experimental setup and results could not be independently confirmed. No technical claims are attributed to this paper in this review. Do not cite it as evidence until the full text is obtained. If the team supplies its PDF, complete this section with the verified objective, equations, baselines, results and limitations.

## Common mathematical framework (explanatory project notation)

For a causal prefix $x_{\\le t}$ and prediction head $i$, let $p_i$ be the vocabulary distribution and define

$$L_i=-\\frac{1}{N_i}\\sum_{t\\in M_i}\\log p_i(x_{t+i}\\mid x_{\\le t}),$$

where $M_i$ is the set of valid label positions and $N_i=|M_i|$. A fully masked head contributes zero in our implementation. NTP minimizes $L_1$; our Standard MTP minimizes $L_1+0.5L_2$.

For Paper 3, the illustrative two-step marginal is

$$p(x_{t+2}=v\\mid c)=\\sum_{u\\in V}p(u\\mid c)p(v\\mid c,u),$$

where $c$ is the observed prefix. This marginal is not the same as independently predicting two tokens or jointly sampling a coherent continuation.

For Paper 4, a conceptual combined objective is $L_{NTP}+\\alpha L_{rank}$. This notation explains the idea; it does not reproduce the exact ranking-loss formulation of the paper.

## Comparison and relevance

| Paper | Main contribution | Candidate use in our project | Evidence status |
|---|---|---|---|
| 1 | Parallel offset supervision | Standard MTP foundation; shared projection | Verified source |
| 2 | Forward/reverse curriculum | Auxiliary weight scheduling | Verified source |
| 3 | Adaptation of pretrained NTP models | Investigate representation mismatch | Verified source |
| 4 | Future-token ranking | Motivation for easier auxiliary supervision | Verified source |
| 5 | Not verified | Defer | Source inaccessible |

## Our Phase 1 baseline

GPT-2 Small; WikiText-2 official splits; 128-token context; one epoch; seed 42; 1,174 optimizer steps; 2,403,584 training input tokens; RTX 4060 Laptop GPU. Both models use the main NTP head for validation.

| Metric | Base NTP | Standard MTP |
|---|---:|---:|
| Parameters | 124,439,808 | 163,037,184 |
| Validation loss | 3.385965 | 3.426681 |
| Validation perplexity | 29.546492 | 30.774332 |
| Validation top-1 accuracy | 39.1337% | 38.8411% |
| Training time (s) | 628.68 | 721.43 |
| Peak allocated memory (MiB) | 2560.12 | 3301.78 |

Standard MTP increases parameter count by about 31%, and primary-head perplexity is about 4.16% higher. The additional task may be difficult, but neither gradient interference nor representation mismatch has been experimentally established. These single-seed results do not prove that MTP is generally inferior. No minimum accuracy threshold is assumed. The test split remains reserved for final evaluation.

## Candidate improvement — not yet approved or implemented

Continuous curriculum-based auxiliary loss weighting is a feasible candidate inspired by Papers 1–4. Keep the same architecture and both heads active; change only the auxiliary loss coefficient:

$$L(s)=L_1+\\lambda(s)L_2,$$

$$\\lambda(s)=0.05+0.45\\min(s/352,1),$$

where s is the number of completed optimizer updates before the current update. The initial coefficient, final coefficient and ramp duration are proposed project settings, not values validated by the cited papers. The hypothesis is that a smaller early auxiliary contribution permits more stable adaptation before increasing future-token supervision. A low loss weight does not necessarily imply a proportionally low gradient norm.

### Proposed Phase 2 evaluation

- Primary outcome: main-head validation perplexity, compared with Standard MTP (30.774332); beating NTP is a secondary goal.
- Secondary outcomes: main-head loss, accuracy, auxiliary-head performance, training time and peak memory.
- Keep starting checkpoint, auxiliary initialization policy, data order, tokenizer, training tokens, optimizer steps and evaluation pipeline matched.
- Controlled tests: constant auxiliary weight 0.05 and constant approximately 0.432 (the schedule's mean across optimizer updates). These separate scheduling effects from a smaller average auxiliary coefficient. The final smaller accumulation group makes token-weighted exposure slightly different.
- Repeat seeds when resources permit, reporting variation; evaluate the held-out test split after model-selection decisions.
- Do not promise improvement, parameter savings or inference speedup. This modification leaves architecture unchanged.

## Reading and verification checklist

- [ ] Team reads full methodologies and experimental tables for Papers 1–4.
- [ ] Obtain Paper 5 PDF or confirm its identifier; otherwise exclude it from the formal references.
- [ ] Choose and justify one improvement after comparing alternatives.
- [ ] Confirm experimental controls and metrics before implementation in Phase 2.
- [ ] Include verified references and AI-assisted drafting disclosure in the research paper.

Use the linked arXiv versions as the source bibliography. This review is a study aid and proposal starter, not a completed independent full-paper replication or a final literature survey.
