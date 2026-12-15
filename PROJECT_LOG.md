# MTP Project — Development Log

**Course:** AIE417 / AIE418 — Selected Topics in AI  
**Current milestone:** Phase 1 — Data pipeline smoke tests passed  
**Document policy:** Living technical record; append an entry after each completed milestone.

## 1. Project objective

Study Multi-Token Prediction (MTP) through a controlled comparison of three causal language models:

| Model | Purpose |
|---|---|
| Base NTP | Predict the next token using a single prediction head. |
| Standard MTP | Predict tokens at offsets +1 and +2 using the same backbone. |
| Improved MTP | Introduce a research-informed modification and evaluate its effect. |

Use identical dataset splits, tokenizer, backbone starting checkpoint and declared training budget. Evaluate the first prediction head consistently. Phase 2 will add the improvement and controlled ablations; the optional bonus concerns independent inference acceleration. No improvement method has been finalized.

## 2. Progress

- [] Select a backbone and download it locally.
- [] Verify local model loading and CUDA inference.
- [] Select and download WikiText-2 Raw v1.
- [] Verify official train, validation and test splits.
- [] Implement tokenization and sequence preparation.
- [] Implement Dataset and DataLoader; pass pipeline smoke tests.
- [ ] Inspect and commit exact dataset revision and reproducibility metadata.
- [ ] Record actual installed dependency versions and model revision/hash.
- [ ] Implement Base NTP and its loss.
- [ ] Run training feasibility test and full baseline training.
- [ ] Implement Standard MTP and unit tests.
- [ ] Compare NTP and MTP; prepare improvement proposal.
- [ ] Phase 2 and bonus work.

Evidence in this document comes from the team's reported terminal outputs and the implementation discussed in chat. The local Windows repository has not been independently inspected. Code descriptions refer to the proposed implementations that produced the reported results; exact file contents may differ.

## 3. Milestone 1 — Local environment and project layout

### Decisions and rationale

- Native Windows, without Docker, Ubuntu or WSL, as requested by the developer working on the project.
- Python virtual environment `.venv` isolates dependencies without container overhead or setup complexity.
- NVIDIA RTX 4060 Laptop GPU (nominal 8 GB VRAM). CUDA inference is verified; training memory and speed are not yet measured.
- Local PyTorch wheel: `D:\torch-2.14.1+cu126-cp313-cp313-win_amd64.whl`. Its filename indicates Python 3.13, Windows x64 and CUDA 12.6. Actual installed version, driver compatibility and wheel provenance should be recorded separately; filename alone does not verify them.
- Keep source code, configuration, original model, processed data and trained checkpoints separate.

### Setup commands (PowerShell)

```powershell
cd D:\MTP-Project
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "D:\torch-2.14.1+cu126-cp313-cp313-win_amd64.whl"
python -m pip install transformers datasets accelerate huggingface_hub safetensors numpy pandas matplotlib tqdm pyyaml pytest tensorboard
python -m pip freeze > requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

These are the setup instructions used in planning; the successful inference output confirms a working CUDA environment, not every installation command or dependency version.

### Directory responsibilities

```text
MTP-Project/
  .venv/                    Local Python environment
  pretrained/gpt2-small/    Original model and tokenizer
  data/raw/wikitext2/       Original dataset splits
  data/processed/wikitext2/ Tokenized sequence arrays
  src/models/               NTP and MTP implementations (planned)
  src/data/                 Preprocessing and loading
  src/training/             Training loop and losses (planned)
  src/evaluation/           Evaluation and metrics (planned)
  src/utils/                Shared paths, seeds, GPU helpers
  configs/                  Data and experiment settings
  scripts/                  Executable entry points
  tests/                    Formal unit tests (planned)
  checkpoints/              Trained model artifacts
  results/                  Logs, metrics and figures
  notebooks/                Optional exploration
  paper/                    Research paper
  bonus/                    Optional inference acceleration
  requirements.txt          Dependency record
  .gitignore                Exclusions for local artifacts
  README.md                 Setup and usage guide
  PROJECT_LOG.md            This living development record
```

## 4. Milestone 2 — Backbone selection and local model setup

### Why GPT-2 Small?

GPT-2 is a decoder-only causal Transformer with accessible hidden states, an established tokenizer and straightforward Hugging Face integration. Its modest size makes repeated experiments more practical than larger language models. It was selected for ease of implementation and controlled research, not because it is the strongest modern model.

| Property | Observed value |
|---|---:|
| Parameters | 124,439,808 |
| Hidden size | 768 |
| Vocabulary size | 50,257 |
| Transformer layers | 12 |
| Peak allocated GPU memory during inference test | 487.11 MB |

Source: https://huggingface.co/openai-community/gpt2

### Download and test

`scripts/download_model.py` uses `huggingface_hub.snapshot_download` with an allowlist of configuration, tokenizer and safetensors files, saving into `pretrained/gpt2-small/`. This avoids downloading redundant weight formats. The reported download fetched 8 files successfully. An unauthenticated-request warning was nonfatal.

`scripts/test_model.py` loads the tokenizer and model using `local_files_only=True`, moves the model to CUDA, switches to evaluation mode and performs greedy generation under `torch.inference_mode()`.

```powershell
python scripts/download_model.py
python scripts/test_model.py
```

Observed output:

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
Model loaded successfully!
Parameters: 124,439,808
Hidden size: 768
Vocabulary size: 50257
Transformer layers: 12
Peak GPU Memory: 487.11 MB
```

Prompt: `Artificial intelligence is`. Generation succeeded but contained repetition, which is not a failure of the loading test. The memory reading is allocated PyTorch memory during inference, not total device usage or training memory.

Keep the original weights unchanged. Each model should initialize from the same original backbone, rather than inheriting extra fine-tuning from another experiment. A separate untied linear vocabulary head would add 768 × 50,257 = 38,597,376 weights (excluding bias); this is an estimate, not an implemented architecture.

## 5. Milestone 3 — Dataset selection, versioning and fixed splits

Selected **WikiText-2 Raw v1**, repository `Salesforce/wikitext`, configuration `wikitext-2-raw-v1`.

Source: https://huggingface.co/datasets/Salesforce/wikitext

Why: English language modeling text, manageable size for repeated training, established official splits, and raw text suitable for the original GPT-2 tokenizer. No new tokenizer or random dataset split is required.

`scripts/download_dataset.py` obtains the dataset repository SHA through `HfApi.dataset_info`, passes that revision to `load_dataset`, saves a DatasetDict to `data/raw/wikitext2/`, and writes `configs/dataset_metadata.json` with repository, configuration, revision, download timestamp, library version, split sizes and local path.

```powershell
python scripts/download_dataset.py
python -c "from datasets import load_from_disk; ds = load_from_disk('data/raw/wikitext2'); print(ds)"
```

The offline loading output verified the following raw row counts:

| Split | Rows | Role |
|---|---:|---|
| Train | 36,718 | Update weights |
| Validation | 3,760 | Monitor training and select settings |
| Test | 4,358 | Final evaluation only |
| Total | 44,836 | |

The exact revision was not pasted into the conversation; inspect `configs/dataset_metadata.json` and commit it. Future downloads must reuse that SHA rather than resolve the latest revision again. Official splits remain separate throughout preprocessing. The random seed does not determine these splits.

## 6. Milestone 4 — Tokenization and sequence preparation

### Pipeline

```text
Official raw split → join rows with newline → GPT-2 tokenizer
→ continuous token stream → overlapping stored blocks
→ .npy arrays → PyTorch Dataset → DataLoader → model
```

`configs/data.yaml` centralizes the following decisions:

| Setting | Value | Rationale |
|---|---|---|
| Tokenizer | Local original GPT-2 | Compatible with pretrained embeddings |
| Context length | 128 | Initial memory-conscious choice |
| Maximum prediction offset | 2 | Support NTP and two-head MTP |
| Stored block length | 130 | 128 context tokens plus two future targets |
| Stride | 128 | Nonoverlapping input contexts; two-token stored overlap |
| Incomplete final block | Drop | Fixed shapes without padding |
| Seed | 42 | Repeatable randomization where supported |
| Micro batch size | 2 | Initial GPU-memory-conscious choice |
| Gradient accumulation | 8 | Planned effective batch size 16 for full accumulation groups |
| DataLoader workers | 0 | Simplify Windows multiprocessing |

The batch and accumulation settings are provisional until a real training feasibility test. The current preprocessing implementation always drops incomplete blocks; the YAML `drop_remainder` field documents that behavior but is not a functioning toggle in the proposed code.

### Tokenization

`src/data/preprocessing.py` defines `tokenize_split()` and `create_sequences()`. Each split is tokenized independently, preserving row order and joining rows with newline separators. No special tokens are added, and no truncation is performed during tokenization. Token IDs are stored as NumPy int32 arrays. This continuous-stream policy can cross article boundaries within a split; it never crosses split boundaries. It is an explicit preprocessing choice, not a course requirement.

### Target alignment

For a simplified context length of 4 and offset 2:

```text
Stored block: A B C D E F
Input:        A B C D
Head +1:      B C D E
Head +2:      C D E F
Next block:           E F G H I J
```

For the actual stored block `s` of length 130:

- Input: `s[0:128]`
- Head 1 target: `s[1:129]`
- Head 2 target: `s[2:130]`

Only the 128 input tokens enter the causal backbone; the extra tokens are targets, not future context. All positions in full blocks have valid targets. Do not shift these labels a second time using the built-in GPT-2 causal LM loss. Use explicit cross entropy between aligned logits and targets. Formal invalid-target masking tests remain required even though current full blocks need no padding.

### Preprocessing execution

`scripts/prepare_data.py` loads YAML and dataset metadata, verifies split names and row counts, loads the local tokenizer, processes each split independently, saves `.npy` arrays and records statistics and SHA-256 hashes in `preprocessing_stats.json`.

```powershell
python -m scripts.prepare_data
```

Run module commands from the project root so `src` imports resolve correctly.

### Observed preprocessing results

| Split | Raw rows | Total tokens | Sequences | Stored shape | Discarded tail tokens (calculated) |
|---|---:|---:|---:|---|---:|
| Train | 36,718 | 2,403,644 | 18,778 | (18778, 130) | 58 |
| Validation | 3,760 | 248,461 | 1,941 | (1941, 130) | 11 |
| Test | 4,358 | 284,614 | 2,223 | (2223, 130) | 68 |
| Total | 44,836 | 2,936,719 | 22,942 | | 137 |

Tail calculation: `total_tokens - ((num_sequences - 1) * 128 + 130)`. Stored arrays overlap by two tokens; stored token counts must not be interpreted as unique corpus token counts.

## 7. Milestone 5 — PyTorch Dataset, DataLoader and verification

`src/data/dataset.py` defines `LanguageModelingDataset` and `create_dataloader()`. The Dataset memory-maps `.npy` files, validates array dimensions and available future tokens, converts samples to `torch.long`, and returns `input_ids`, `attention_mask` and already-shifted `targets`. The DataLoader uses a seeded generator, shuffles only training data when configured, enables pinned memory when CUDA is available and retains the final batch.

| Tensor | Single sample (MTP) | Full batch (MTP) |
|---|---|---|
| input_ids | [128] | [2, 128] |
| attention_mask | [128] | [2, 128] |
| targets | [2, 128] | [2, 2, 128] |
| logits per head (planned) | [128, 50257] | [2, 128, 50257] |

For NTP, instantiate with `num_heads=1`; the target head dimension becomes 1. Inputs remain identical.

`scripts/test_data.py` checks a batch from each split for shapes, integer types, vocabulary bounds, all-one attention masks and offset alignment. It also checks the full targets of the first stored sample, including future tokens.

```powershell
python -m scripts.test_data
```

Observed results:

| Split | Sequences | Batches | Smoke test |
|---|---:|---:|---|
| Train | 18,778 | 9,389 | PASS |
| Validation | 1,941 | 971 | PASS |
| Test | 2,223 | 1,112 | PASS |

Validation and test have a final batch of size 1. All reported first batches have shape `[2,128]` for inputs and masks and `[2,2,128]` for targets.

Observed training sample alignment:

```text
Input:  [284, 262, 49798, 22772, 412, 5796, 623, 422, 15533, 284]
Head 1: [262, 49798, 22772, 412, 5796, 623, 422, 15533, 284, 16236]
Head 2: [49798, 22772, 412, 5796, 623, 422, 15533, 284, 16236, 837]
```

Final reported message: `All data pipeline tests passed!`

This is a smoke test, not exhaustive coverage of all samples or proof of correct model loss/gradient flow. The test split was inspected for structural correctness only; no model performance on it has been used to tune settings.

## 8. File-by-file reference

| File or path | Responsibility | Status |
|---|---|---|
| `scripts/download_model.py` | Download selected model files locally | Successful run reported |
| `scripts/test_model.py` | CUDA inference, architecture and memory check | Successful run reported |
| `scripts/check_gpu.py` | Standalone CUDA diagnostics | Proposed; separate run not reported |
| `scripts/download_dataset.py` | Download and version dataset | Local dataset verified; metadata contents not inspected |
| `configs/dataset_metadata.json` | Dataset identity and exact revision | Used by successful preprocessing; exact SHA not supplied |
| `configs/data.yaml` | Shared data and initial batch settings | Used by pipeline |
| `src/utils/paths.py` | Portable project-root-relative paths | Used by pipeline |
| `src/utils/seed.py` | Seed Python, NumPy and Torch RNGs | Used by preprocessing |
| `src/data/preprocessing.py` | Tokenize and create fixed blocks | Successful run reported |
| `src/data/dataset.py` | Dataset and DataLoader | Smoke test passed |
| `scripts/prepare_data.py` | Validate, preprocess, save and hash data | Successful run reported |
| `scripts/test_data.py` | Structural and shifting smoke tests | Successful run reported |
| `pretrained/gpt2-small/` | Original model/tokenizer artifacts | Local load verified |
| `data/raw/wikitext2/` | Saved official dataset splits | Local load verified |
| `data/processed/wikitext2/train.npy` | Training blocks | Generated |
| `data/processed/wikitext2/validation.npy` | Validation blocks | Generated |
| `data/processed/wikitext2/test.npy` | Test blocks | Generated |
| `data/processed/wikitext2/preprocessing_stats.json` | Counts, settings and hashes | Saved; contents not independently inspected |
| `src/**/__init__.py` | Package markers | Scaffold proposed |
| `requirements.txt` | Installed dependency versions | Proposed freeze; contents unverified |
| `.gitignore` | Exclude local weights, data and environment | Proposed; contents unverified |
| `README.md` | Repository usage documentation | Scaffold proposed |
| `PROJECT_LOG.md` | Living engineering record | This document |

Remaining scaffold files are not completed implementations: `src/models/{base_ntp,standard_mtp,improved_mtp}.py`, `src/training/{trainer,losses}.py`, `src/evaluation/{evaluator,metrics}.py`, `src/utils/gpu.py`, `configs/{base_ntp,standard_mtp,improved_mtp}.yaml`, `scripts/{train,evaluate}.py`, `tests/{test_target_shifting,test_masking,test_gradient_flow}.py`.

## 9. Reproducibility and repository policy

Commit source code, configs, metadata, test code, logs/metrics and this document. Exclude `.venv`, original large weights, local datasets and large checkpoints from ordinary Git; document how to retrieve required artifacts. Do not exclude the small metadata records with the large data files.

```powershell
Get-Content configs/dataset_metadata.json
Get-Content data/processed/wikitext2/preprocessing_stats.json
Copy-Item data/processed/wikitext2/preprocessing_stats.json results/metrics/preprocessing_stats.json
python -m pip freeze > requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda)"
Get-FileHash pretrained/gpt2-small/model.safetensors -Algorithm SHA256
```

Record model repository revision if recoverable from download metadata, plus hashes of model weights and tokenizer files. Preserve the exact dataset revision and use it in future download scripts. Seeds improve reproducibility but do not guarantee bitwise-identical GPU training. Record hardware, precision, library versions, training budget and metric definitions before comparison. Document AI-assisted development and distinguish original, adapted and reused code.

## 10. Next milestone — Base NTP

1. Implement a wrapper around the local GPT-2 checkpoint.
2. Use the shared dataset with one target head; compute explicit aligned cross entropy without double shifting.
3. Verify forward shapes, finite loss and backward gradients.
4. Run a small GPU training feasibility test, measure peak memory and step time, then finalize precision, batch size and budget.
5. Train and save the baseline with logs and configuration.
6. Evaluate validation loss, perplexity and top-1 token accuracy; record training time and peak GPU memory. Reserve test performance for final evaluation.
7. Append actual results and implementation decisions here before proceeding to Standard MTP.

## 11. Future update template

Append a new section after each milestone; do not overwrite earlier experimental evidence. Correct mistakes explicitly and preserve the reason for changes.

```markdown
### Milestone N — Title
- Date / contributor / commit:
- Objective:
- Files created or modified:
- Implementation details:
- Why this approach was chosen:
- Alternatives considered:
- Commands executed:
- Configuration and environment:
- Actual results and evidence:
- Tests passed / failed:
- Limitations and unresolved issues:
- Decisions affecting reproducibility:
- Next step:
```

**Current conclusion:** Local model inference and data pipeline smoke tests succeeded. No baseline training, MTP implementation, improvement or inference bonus has been completed yet.


## Milestone: Base NTP Implementation

Status: Completed — Smoke Test Passed

### Implemented Files

- src/models/base_ntp.py
- src/training/losses.py
- src/evaluation/metrics.py
- configs/base_ntp.yaml
- scripts/test_ntp.py

### Verified Results

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- BF16 support: True
- Total parameters: 124,439,808
- Trainable parameters: 124,439,808
- Loss: 4.327603340148926
- Perplexity: 75.76249188367915
- Top-1 accuracy: 23.44%
- Gradient flow: Passed
- Peak allocated memory: 1329.38 MiB
- Peak reserved memory: 1764.00 MiB

### Limitations

The smoke test used a single training batch.
No optimizer step was performed.
These results are not full validation metrics.

### Next Milestone

Implement the shared training engine.



## Milestone: Shared Training Engine and Pilot Training

Status: Completed

### Implemented Files

- src/evaluation/metrics.py (updated)
- src/evaluation/evaluator.py
- src/utils/gpu.py
- src/training/trainer.py
- configs/base_ntp.yaml (updated)
- scripts/train.py

### Design Decisions

- Use a shared trainer for all model variants.
- Evaluate only the next-token prediction head.
- Aggregate evaluation metrics by valid token count.
- Use AdamW with BF16 mixed precision.
- Use gradient accumulation to reduce memory usage.
- Separate pilot and full training artifacts.
- Initialize each experiment from the original GPT-2.

### Pilot Configuration

- Optimizer steps: 20
- Micro batch size: 2
- Gradient accumulation: 8
- Effective batch size: 16
- Training input tokens: 40,960
- Validation tokens: 12,800

### Experimental Results

| Metric | Before | After |
|---|---:|---:|
| Validation loss | 3.921884 | 3.498004 |
| Perplexity | 50.495472 | 33.049426 |
| Top-1 accuracy | 32.8281% | 38.1797% |

### Hardware Performance

- GPU: NVIDIA RTX 4060 Laptop GPU
- Training time: 11.3994 seconds
- Throughput: 3593.17 tokens/second
- Peak allocated memory: 2560.12 MiB
- Peak reserved memory: 2824.00 MiB

### Limitations

- Evaluation was limited to 50 validation batches.
- Pilot results are not final benchmark results.
- Full training time is estimated from pilot throughput.
- Independent checkpoint evaluation is pending.
- Explicit parameter-change verification is pending.

### Conclusion

The training engine successfully completed 20 optimizer
steps and saved a checkpoint. Validation metrics improved
after pilot fine-tuning.

### Next Milestone

Full Base NTP fine-tuning for one epoch, followed by
complete validation and checkpoint evaluation.



## Milestone: Full Base NTP Fine-Tuning

Status: Completed Successfully

### Experimental Configuration

- Model: GPT-2 Small
- Parameters: 124,439,808
- Dataset: WikiText-2 Raw v1
- Epochs: 1
- Sequence length: 128
- Micro batch size: 2
- Gradient accumulation: 8
- Effective batch size: 16
- Learning rate: 5e-5
- Optimizer: AdamW
- Precision: BF16
- Seed: 42

### Full Validation Results

| Metric | Pretrained | Fine-tuned |
|---|---:|---:|
| Loss | 4.124363 | 3.385965 |
| Perplexity | 61.828394 | 29.546492 |
| Top-1 accuracy | 30.2977% | 39.1337% |
| Evaluated tokens | 248448 | 248448 |

### Training Performance

- Training objective loss: 3.505530
- Optimizer steps: 1174
- Input tokens: 2403584
- Training time: 628.677211 seconds
- Throughput: 3823.24 tokens/second
- Peak allocated memory: 2560.12 MiB
- Peak reserved memory: 2824.00 MiB
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU

### Saved Artifacts

- checkpoints/base_ntp/full/epoch_1.pt
- checkpoints/base_ntp/full/history.json
- results/metrics/base_ntp/full/config.yaml
- results/metrics/base_ntp/full/results.json

### Conclusion

Full fine-tuning successfully improved GPT-2 performance
on the complete WikiText-2 validation set.

Validation loss decreased by approximately 17.90%.
Perplexity decreased by approximately 52.21%.
Top-1 accuracy increased by 8.84 percentage points.

### Limitations

- Only one training seed has been evaluated.
- Test-set evaluation has not been performed.
- Independent checkpoint verification is pending.
- Equal input-token budgets do not imply equal compute costs.

### Next Milestone

Verify the saved checkpoint independently, then implement
and test the Standard MTP architecture.




## Milestone: Standard MTP Implementation

Status: GPU Smoke Test Passed

### Architecture

- Shared pretrained GPT-2 backbone.
- Original pretrained next-token prediction head.
- One independent auxiliary linear prediction head.
- Auxiliary head predicts the token at offset +2.
- Auxiliary head uses random normal initialization.
- Weighted objective: L1 + 0.5 * L2.
- No bias in the auxiliary linear layer.

### Implemented Files

- src/models/standard_mtp.py
- src/training/losses.py (updated)
- configs/standard_mtp.yaml
- scripts/test_mtp.py

### Verified Results

- Total parameters: 163,037,184
- Trainable parameters: 163,037,184
- Additional parameters: 38,597,376
- Parameter increase: 31.02%
- Initial Head 1 equivalence: Passed
- Input shape: [2, 128]
- Targets shape: [2, 2, 128]
- Logits shape: [2, 2, 128, 50257]

### Smoke Test Metrics

- Head 1 loss: 4.327603340148926
- Head 2 loss: 20.2232666015625
- Total weighted loss: 14.439236640930176
- Head 1 perplexity: 75.76249188367915
- Head 1 accuracy: 23.44%
- Head 2 accuracy: 0.00%

### Gradient Flow

- Shared backbone: Passed
- Main prediction head: Passed
- Auxiliary prediction head: Passed

### Hardware Performance

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- BF16 support: True
- Peak allocated memory: 1651.47 MiB
- Peak reserved memory: 2260.00 MiB

### Observations

The original next-token head produced equivalent
predictions to the pretrained NTP model.

The randomly initialized auxiliary head exhibited
a high initial cross-entropy loss.

This motivates investigating auxiliary loss weighting
and initialization strategies in future experiments.

### Limitations

- Results are from a single training batch.
- No optimizer update was performed in this smoke test.
- Formal unit test results are pending verification.
- Full validation and training are pending.

### Next Milestone

Integrate Standard MTP into the shared training
and evaluation pipelines, run formal unit tests,
and complete a 20-step pilot experiment.



## Milestone: Standard MTP Unit Tests and Pilot Training

Status: Completed Successfully

### Implemented and Updated Files

- src/models/factory.py
- src/training/losses.py
- scripts/train.py
- scripts/evaluate.py
- tests/test_target_shifting.py
- tests/test_masking.py
- tests/test_gradient_flow.py

### Design Decisions

- Centralized model creation using a model factory.
- Centralized loss selection using a loss factory.
- Reused the shared training and evaluation pipelines.
- Preserved identical input-token budgets for NTP and MTP.
- Used fixed auxiliary loss weighting of 0.5.
- Evaluated only the main next-token prediction head.

### Unit Test Results

- Total tests: 11
- Passed: 11
- Failed: 0
- Execution time: 15.74 seconds

Verified target shifting, valid-position masking,
gradient propagation, optimizer updates, and causality.

### Pilot Configuration

- Optimizer steps: 20
- Training input tokens: 40960
- Validation tokens: 12800
- Micro batch size: 2
- Gradient accumulation: 8
- Learning rate: 5e-5
- Precision: BF16
- Seed: 42

### Pilot Comparison

| Metric | Base NTP | Standard MTP |
|---|---:|---:|
| Initial validation loss | 3.921884 | 3.921884 |
| Final validation loss | 3.498004 | 3.711002 |
| Perplexity | 33.049426 | 40.894764 |
| Accuracy | 38.1797% | 35.6641% |
| Training time (s) | 11.3994 | 12.5219 |
| Throughput (tokens/s) | 3593.17 | 3271.08 |
| Peak allocated memory (MiB) | 2560.12 | 3301.78 |
| Peak reserved memory (MiB) | 2824.00 | 3600.00 |

### Observations

Both models improved after pilot fine-tuning.

The Standard MTP model achieved weaker next-token
validation performance than Base NTP after 20 updates.

Standard MTP introduced approximately:

- 31.02% additional parameters.
- 9.85% additional training time.
- 28.97% additional allocated GPU memory.
- 8.96% lower input-token throughput.

### Research Hypothesis

The randomly initialized auxiliary prediction head
may introduce early optimization interference.

A curriculum-based auxiliary loss weighting strategy
could potentially improve training behavior.

This hypothesis requires literature review,
controlled experiments, and ablation studies.

### Saved Artifacts

- checkpoints/standard_mtp/pilot/epoch_1.pt
- checkpoints/standard_mtp/pilot/history.json
- results/metrics/standard_mtp/pilot/config.yaml
- results/metrics/standard_mtp/pilot/results.json

### Limitations

- Only 20 optimizer updates were performed.
- Evaluation used 50 validation batches.
- Only one random seed was evaluated.
- Gradient interference has not been measured directly.
- Pilot results cannot establish final model superiority.
- Equal input-token budgets do not imply equal compute.

### Next Milestone

Complete one full epoch of Standard MTP fine-tuning,
verify the saved checkpoint independently, and compare
full validation results against the Base NTP model.



## Milestone: Full Standard MTP Training and Evaluation

Status: Completed Successfully

### Experimental Configuration

- Backbone: GPT-2 Small
- Prediction heads: 2
- Parameters: 163,037,184
- Auxiliary loss weight: 0.5
- Dataset: WikiText-2 Raw v1
- Epochs: 1
- Sequence length: 128
- Micro batch size: 2
- Gradient accumulation: 8
- Effective batch size: 16
- Learning rate: 5e-5
- Precision: BF16
- Optimizer: AdamW
- Seed: 42

### Full Validation Comparison

| Metric | Base NTP | Standard MTP |
|---|---:|---:|
| Parameters | 124439808 | 163037184 |
| Initial validation loss | 4.124363 | 4.124363 |
| Final validation loss | 3.385965 | 3.426681 |
| Perplexity | 29.546492 | 30.774332 |
| Accuracy (%) | 39.1337 | 38.8411 |
| Training time (s) | 628.6772 | 721.4272 |
| Throughput (tokens/s) | 3823.24 | 3331.71 |
| Peak allocated memory (MiB) | 2560.12 | 3301.78 |
| Peak reserved memory (MiB) | 2824.00 | 3600.00 |
| Optimizer steps | 1174 | 1174 |
| Training input tokens | 2403584 | 2403584 |
| Validation tokens | 248448 | 248448 |

### Independent Checkpoint Verification

Status: Passed for Standard MTP

The saved Standard MTP checkpoint was loaded in
a separate evaluation process.

The validation loss, perplexity, accuracy, and
evaluated token count exactly matched the metrics
recorded immediately after training.

### Observations

Both models improved relative to pretrained GPT-2.

Under the selected experimental budget, Base NTP
achieved slightly better next-token predictive
performance than Standard MTP.

Standard MTP introduced:

- 31.02% additional parameters.
- 14.75% additional training time.
- 28.97% additional allocated GPU memory.
- 12.86% lower input-token throughput.
- 4.16% higher final validation perplexity.
- 0.293 percentage points lower accuracy.

The relative performance gap was smaller in the
full experiment than in the pilot experiment.

However, the pilot and full experiments used
different validation coverage.

### Research Hypothesis

Early optimization interference from the randomly
initialized auxiliary prediction head may contribute
to weaker next-token prediction performance.

Curriculum-based auxiliary loss weighting is a
potential improvement to investigate.

Alternative explanations include initialization,
task difficulty, and training-budget limitations.

### Saved Artifacts

- checkpoints/standard_mtp/full/epoch_1.pt
- checkpoints/standard_mtp/full/history.json
- results/metrics/standard_mtp/full/config.yaml
- results/metrics/standard_mtp/full/results.json
- results/metrics/standard_mtp/independent_evaluation/full/epoch_1/validation.json

### Limitations

- Only one training seed was evaluated.
- Only one training epoch was used.
- Test-set evaluation has not been performed.
- Equal token budgets do not imply equal compute.
- Gradient interference has not been measured directly.
- Auxiliary-head validation quality was not recorded.
- Independent Base NTP verification is pending.

### Next Milestone

Implement automated experiment comparison,
generate research figures, review relevant literature,
and design the proposed Improved MTP method.






## Milestone: Experiment Comparison and Reproducibility

Status: Completed Successfully

### Implemented File

- scripts/compare_models.py

### Purpose

Automate experimental comparisons directly from saved
training results without manually copying metrics.

The script generates CSV tables, Markdown tables,
relative comparisons, and publication-quality figures.

### Verified Outputs

- results/metrics/comparison/full/
- results/metrics/comparison/pilot/
- results/figures/comparison/full/
- results/figures/comparison/pilot/

### Experimental Budget Verification

The following recorded properties matched between
Base NTP and Standard MTP:

- Training input tokens
- Validation tokens
- Optimizer steps
- Epochs
- Random seed
- GPU

### Independent Checkpoint Verification

Both Base NTP and Standard MTP checkpoints were
successfully loaded in independent evaluation processes.

All validation metrics exactly matched the corresponding
post-training results.

### Dataset Version

Dataset: Salesforce/wikitext
Configuration: wikitext-2-raw-v1
Revision: b08601e04326c79dfdd32d625aee71d232d685c3
Datasets library version: 5.2.0
Split policy: Official splits

The exact revision should be pinned in the dataset
download script to support reproducibility.

### Final Relative Comparison

Standard MTP compared with Base NTP:

- Parameters: +31.0169%
- Validation loss: +1.2025%
- Perplexity: +4.1556%
- Training time: +14.7532%
- Throughput: -12.8565%
- Peak allocated memory: +28.9698%
- Peak reserved memory: +27.4788%
- Accuracy: -0.2926 percentage points

### Proposed Research Improvement

Curriculum-Based Auxiliary Loss Weighting.

The proposed method gradually increases the auxiliary
prediction loss weight during early training.

Primary target metric: Main-head validation perplexity.

The proposed method has not yet been implemented
or experimentally validated.

### Limitations

- Experiments currently use one random seed.
- Training is limited to one epoch.
- Test-set evaluation remains pending.
- Budget checks do not prove identical compute or
  independently verify sample order.
- Gradient interference has not been measured directly.

### Next Milestone

Complete the literature review, formalize the research
proposal, prepare the draft research paper, and organize
the public GitHub repository.


## Milestone: Additional Training Budget Experiment

### Objective

Investigate whether increasing the number of training epochs
improves the validation performance of the Base NTP model.

### Experimental Setup

All original experimental settings were preserved except
for the number of training epochs.

- Backbone: GPT-2 Small
- Dataset: WikiText-2
- Context length: 128 tokens
- Learning rate: 5e-5
- Batch size: 2
- Gradient accumulation steps: 8
- Random seed: 42
- Optimizer: AdamW
- Precision: BF16
- Original training budget: 1 epoch
- Extended training budget: 3 epochs

The experiment started from the original pretrained GPT-2
checkpoint rather than the previously fine-tuned checkpoint.

### Experimental Results

| Metric | Epoch 1 | Epoch 2 | Epoch 3 |
|--------|---------|---------|---------|
| Training loss | 3.505530 | 3.241735 | 3.096496 |
| Validation loss | 3.385965 | 3.384288 | 3.395785 |
| Validation perplexity | 29.546492 | 29.496981 | 29.838077 |
| Validation accuracy | 39.1337% | 39.2863% | 39.2388% |
| Cumulative optimizer steps | 1174 | 2348 | 3522 |
| Training time (seconds) | 619.69 | 1126.00 | 644.52 |
| Peak GPU memory (MiB) | 2560.12 | 2560.12 | 2560.12 |

### Key Observations

1. The first epoch reproduced the original Base NTP
   training and validation metrics exactly.

2. Increasing the training budget from one to two epochs
   improved validation accuracy by approximately 0.153
   percentage points.

3. The third epoch reduced training loss but increased
   validation loss and perplexity.

4. The divergence between training and validation loss
   suggests the onset of overfitting under the current
   experimental configuration.

5. The extended experiment required approximately
   39.84 minutes of training time, excluding validation
   and checkpoint saving.

6. The additional computational cost did not produce
   a substantial validation performance improvement.

7. The second epoch took considerably longer than the
   other epochs. The cause was not investigated.

### Decision

The original one-epoch training configuration will remain
the official experimental baseline for Phase One.

The three-epoch experiment will not replace the original
results because its limited validation improvement does
not justify the additional computational cost.

The Standard MTP three-epoch experiment was not executed.

The temporary configurations, checkpoints, and raw outputs
are designated for removal. The numerical results and
observations are preserved in this document.

### Final Baseline Configuration

| Parameter | Value |
|-----------|-------|
| Backbone | GPT-2 Small |
| Dataset | WikiText-2 |
| Training epochs | 1 |
| Sequence length | 128 |
| Learning rate | 5e-5 |
| Batch size | 2 |
| Gradient accumulation steps | 8 |
| Effective batch size | 16 |
| Optimizer | AdamW |
| Random seed | 42 |
| Precision | BF16 |
| Optimizer steps | 1174 |
| Training input tokens | 2403584 |
| Standard MTP heads | 2 |
| Standard MTP loss weights | [1.0, 0.5] |

### Official Phase One Results

| Metric | Base NTP | Standard MTP |
|--------|----------|--------------|
| Parameters | 124439808 | 163037184 |
| Validation loss | 3.385965 | 3.426681 |
| Validation perplexity | 29.546492 | 30.774332 |
| Validation accuracy | 39.1337% | 38.8411% |
| Training time (seconds) | 628.68 | 721.43 |
| Peak GPU memory (MiB) | 2560.12 | 3301.78 |

### Limitations

- The extended training experiment was conducted only
  on Base NTP.
- Only one random seed was evaluated.
- Alternative learning rates, learning rate schedulers,
  context lengths, and datasets were not evaluated.
- These results do not establish that one epoch is
  universally optimal.
- Absolute performance has not been benchmarked against
  published results using an identical evaluation setup.

### Conclusion

Increasing the training duration alone did not substantially
improve validation performance under the tested conditions.

The project will therefore retain the original controlled
experimental setup and focus on a research-driven technical
improvement to Multi-Token Prediction.

The objective is to investigate the effectiveness of the
proposed MTP improvement rather than pursue an arbitrary
accuracy threshold.

### Next Milestone

- Conduct a literature review using at least three
  relevant research sources.
- Select and justify one technical MTP improvement.
- Define the expected benefits and evaluation metrics.
- Design the Phase Two experimental plan.
- Complete the Phase One draft research paper.
- Finalize the GitHub repository.