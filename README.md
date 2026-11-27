# Multi-Token Prediction (MTP) — GPT-2

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-red)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

## Table of Contents

- [Project Overview](#1-project-overview)
- [Model Architecture](#2-model-architecture)
- [System Requirements](#3-system-requirements)
- [Installation](#4-installation)
- [Download GPT-2](#5-download-gpt-2)
- [Dataset Preparation](#6-dataset-preparation)
- [Project Structure](#7-project-structure)
- [Source Code Guide](#8-source-code-guide)
- [Testing](#9-testing)
- [Training](#10-training)
- [Checkpoints](#11-checkpoints)
- [Evaluation](#12-evaluation)
- [Model Comparison](#13-model-comparison)
- [Experimental Results](#14-experimental-results)
- [Reproducibility](#15-reproducibility)
- [Troubleshooting](#16-troubleshooting)
- [Repository Storage Policy](#17-repository-storage-policy)
- [Project Roadmap](#18-project-roadmap)
- [Limitations](#19-limitations)
- [References](#20-references)
- [Project Documentation](#21-project-documentation)

---

## 1. Project Overview

This project investigates Multi-Token Prediction (MTP) as an
alternative training objective for autoregressive language models.

The project is developed as part of the AIE417 / AIE418
university course project.

The main objective is to implement, evaluate, and compare
three language modeling approaches under controlled
experimental conditions.

| Model | Description | Status |
|---|---|---|
| Base NTP | Standard GPT-2 next-token prediction | Completed |
| Standard MTP | GPT-2 with multiple prediction heads | Completed |
| Improved MTP | Research-driven improvement of MTP | Planned |

All models use the same pretrained GPT-2 backbone,
dataset splits, tokenizer, and shared evaluation pipeline.

---

## 2. Model Architecture

### 2.1 Base NTP

The baseline model uses the original GPT-2 architecture
with a single language modeling head that predicts the
next token.

- Backbone: GPT-2 Small
- Hidden size: 768
- Transformer layers: 12
- Vocabulary size: 50,257
- Parameters: 124,439,808
- Training approach: Full fine-tuning

```text
Input Tokens
     |
     v
GPT-2 Backbone
     |
     v
Original LM Head
     |
     v
Predict Token t+1
```

Training objective:

```text
L_NTP = L1
```

### 2.2 Standard MTP

The standard MTP model extends GPT-2 by introducing
an additional prediction head.

- Head 1 predicts token t+1.
- Head 2 predicts token t+2.
- Both heads share the same GPT-2 backbone.
- The original pretrained LM head is preserved.
- The auxiliary head is randomly initialized.
- Parameters: 163,037,184

```text
             Input Tokens
                  |
                  v
          GPT-2 Backbone
                  |
          Hidden States
             /       \
            /         \
           v           v
      Main Head    Auxiliary Head
           |           |
           v           v
         t+1          t+2
```

Training objective:

```text
L_MTP = L1 + 0.5 * L2
```

The additional prediction head introduces:

```text
768 * 50,257 = 38,597,376 additional parameters
```

### 2.3 Improved MTP

The improved model will introduce a research-informed
modification to the standard MTP approach.

The final improvement method will be selected following
literature review and experimental planning.

Implementation and evaluation are planned for Phase Two.

---

## 3. System Requirements

### Software

- Python 3.13 recommended
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Git
- Compatible NVIDIA GPU driver

### Original Development Environment

| Component | Specification |
|---|---|
| Operating system | Windows |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| Precision | BF16 |
| Framework | PyTorch |
| IDE | Visual Studio Code |

Other NVIDIA GPUs may be used with compatible PyTorch
installations and sufficient GPU memory.

The current training and evaluation pipeline requires CUDA.

CPU, Apple MPS, and other accelerator backends are not
currently supported by the training scripts.

---

## 4. Installation

### Step 1 — Clone the Repository

```bash
git clone <repository-url>
cd MTP-Project
```

Replace `<repository-url>` with the actual GitHub repository
URL and adjust the directory name if necessary.

### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3 — Activate the Virtual Environment

#### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

#### Linux / macOS

```bash
source .venv/bin/activate
```

### Step 4 — Upgrade Installation Tools

```bash
python -m pip install --upgrade pip setuptools wheel
```

### Step 5 — Install PyTorch

Install the appropriate PyTorch version for your operating
system, Python version, GPU, and driver.

Official installation guide:

https://pytorch.org/get-started/locally/

Select the appropriate installation options and execute
the generated installation command.

Do not use a platform-specific PyTorch wheel from
another developer's machine.

### Step 6 — Install Project Dependencies

```bash
python -m pip install -r requirements.txt
```

Verify dependency compatibility:

```bash
python -m pip check
```

Expected output when no dependency conflicts exist:

```text
No broken requirements found.
```

### Step 7 — Verify GPU Availability

```bash
python -m scripts.check_gpu
```

This script checks:

- PyTorch version.
- CUDA availability.
- GPU name.
- GPU memory.
- BF16 support.
- Basic GPU computation.

---

## 5. Download GPT-2

Pretrained model weights are not included in this repository
due to their size.

Download GPT-2 Small using the provided script:

```bash
python -m scripts.download_model
```

Alternatively:

```bash
python scripts/download_model.py
```

### Model Source

https://huggingface.co/openai-community/gpt2

### Download Location

```text
pretrained/gpt2-small/
```

The download includes:

- Pretrained model weights.
- Model configuration.
- Generation configuration.
- Tokenizer configuration.
- Vocabulary files.
- Tokenizer files.

### Verify the Downloaded Model

```bash
python -m scripts.test_model
```

This script loads the pretrained GPT-2 model locally
and performs a basic text generation test.

An internet connection is required for the initial
download. Subsequent model loading uses local files.

---

## 6. Dataset Preparation

### Dataset Information

| Property | Value |
|---|---|
| Dataset | WikiText-2 |
| Configuration | wikitext-2-raw-v1 |
| Language | English |
| Tokenizer | GPT-2 |
| Split policy | Official dataset splits |
| Input sequence length | 128 |
| Maximum prediction offset | 2 |
| Stored sequence length | 130 |

Dataset source:

https://huggingface.co/datasets/Salesforce/wikitext

### Step 1 — Download the Dataset

```bash
python -m scripts.download_dataset
```

Download location:

```text
data/raw/wikitext2/
```

Dataset metadata:

```text
configs/dataset_metadata.json
```

### Step 2 — Preprocess the Dataset

```bash
python -m scripts.prepare_data
```

The preprocessing pipeline performs:

- GPT-2 tokenization.
- Independent processing of each dataset split.
- Fixed-length sequence construction.
- Future-token target preparation.
- Removal of incomplete sequences.
- Saving processed sequences and statistics.

Processed data location:

```text
data/processed/wikitext2/
```

### Target Construction Example

```text
Stored sequence: [A, B, C, D, E, F]

Input tokens:    [A, B, C, D]
Head 1 targets:  [B, C, D, E]
Head 2 targets:  [C, D, E, F]
```

The future tokens are used only as training targets
and are not provided as additional model inputs.

### Step 3 — Validate the Dataset

```bash
python -m scripts.test_data
```

This script verifies:

- Input dimensions.
- Target dimensions.
- Token ranges.
- Attention masks.
- Target shifting.
- Dataset consistency.

### Dataset Statistics

| Split | Raw rows | Processed sequences |
|---|---:|---:|
| Training | 36,718 | 18,778 |
| Validation | 3,760 | 1,941 |
| Testing | 4,358 | 2,223 |
| Total | 44,836 | 22,942 |

---

## 7. Project Structure

```text
MTP-Project/
│
├── configs/
│   ├── base_ntp.yaml
│   ├── standard_mtp.yaml
│   ├── improved_mtp.yaml
│   ├── data.yaml
│   └── dataset_metadata.json
│
├── src/
│   ├── __init__.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base_ntp.py
│   │   ├── standard_mtp.py
│   │   ├── improved_mtp.py
│   │   └── factory.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   └── preprocessing.py
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   └── losses.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluator.py
│   │   └── metrics.py
│   │
│   └── utils/
│       ├── __init__.py
│       ├── paths.py
│       ├── seed.py
│       └── gpu.py
│
├── scripts/
│   ├── check_gpu.py
│   ├── download_model.py
│   ├── test_model.py
│   ├── download_dataset.py
│   ├── prepare_data.py
│   ├── test_data.py
│   ├── test_ntp.py
│   ├── test_mtp.py
│   ├── train.py
│   ├── evaluate.py
│   └── compare_models.py
│
├── tests/
│   ├── test_target_shifting.py
│   ├── test_masking.py
│   └── test_gradient_flow.py
│
├── pretrained/
│   └── gpt2-small/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── checkpoints/
│   ├── base_ntp/
│   ├── standard_mtp/
│   └── improved_mtp/
│
├── results/
│   ├── logs/
│   ├── metrics/
│   └── figures/
│
├── notebooks/
├── paper/
├── bonus/
├── requirements.txt
├── .gitignore
├── PROJECT_LOG.md
└── README.md
```

Generated directories may not exist immediately after
cloning the repository.

They are created as needed by the relevant scripts.

The improved MTP files are reserved for Phase Two.

---

## 8. Source Code Guide

### 8.1 Model Implementation

| File | Responsibility |
|---|---|
| `src/models/base_ntp.py` | Implements the original GPT-2 next-token prediction model. |
| `src/models/standard_mtp.py` | Implements GPT-2 with an additional future-token prediction head. |
| `src/models/improved_mtp.py` | Reserved for the improved MTP implementation. |
| `src/models/factory.py` | Constructs the selected model from its configuration. |

### 8.2 Data Pipeline

| File | Responsibility |
|---|---|
| `src/data/preprocessing.py` | Tokenizes text and constructs fixed-length sequences. |
| `src/data/dataset.py` | Loads processed sequences, creates shifted targets, and constructs DataLoaders. |

### 8.3 Training Pipeline

| File | Responsibility |
|---|---|
| `src/training/trainer.py` | Handles training, gradient accumulation, optimization, checkpoint saving, and training statistics. |
| `src/training/losses.py` | Implements NTP loss, weighted MTP loss, and invalid-target masking. |

### 8.4 Evaluation Pipeline

| File | Responsibility |
|---|---|
| `src/evaluation/evaluator.py` | Evaluates the main next-token prediction head consistently across models. |
| `src/evaluation/metrics.py` | Calculates cross-entropy loss, perplexity, and token accuracy. |

### 8.5 Utilities

| File | Responsibility |
|---|---|
| `src/utils/paths.py` | Defines centralized project paths. |
| `src/utils/seed.py` | Sets random seeds for reproducibility. |
| `src/utils/gpu.py` | Measures GPU memory usage and synchronized training time. |

### 8.6 Configuration Files

| File | Responsibility |
|---|---|
| `configs/data.yaml` | Dataset paths, preprocessing, and data-loading settings. |
| `configs/base_ntp.yaml` | Baseline model and training hyperparameters. |
| `configs/standard_mtp.yaml` | Standard MTP settings and prediction-head loss weights. |
| `configs/improved_mtp.yaml` | Reserved for the improved model configuration. |
| `configs/dataset_metadata.json` | Dataset source, revision, and split information. |

### 8.7 Executable Scripts

| Script | Purpose |
|---|---|
| `check_gpu.py` | Checks GPU and CUDA compatibility. |
| `download_model.py` | Downloads GPT-2 and its tokenizer. |
| `test_model.py` | Verifies model loading and text generation. |
| `download_dataset.py` | Downloads WikiText-2 and records metadata. |
| `prepare_data.py` | Tokenizes and prepares the dataset. |
| `test_data.py` | Validates processed data and target alignment. |
| `test_ntp.py` | Tests baseline forward and backward passes. |
| `test_mtp.py` | Tests MTP outputs, loss, and gradient flow. |
| `train.py` | Trains the selected model using a YAML configuration. |
| `evaluate.py` | Loads and evaluates a trained checkpoint. |
| `compare_models.py` | Compares experimental results and generates figures. |

### 8.8 Unit Tests

| File | Responsibility |
|---|---|
| `tests/test_target_shifting.py` | Verifies target offsets and sequence construction. |
| `tests/test_masking.py` | Verifies invalid-target masking and weighted loss. |
| `tests/test_gradient_flow.py` | Verifies gradient propagation, parameter updates, and causality. |

---

## 9. Testing

### Run All Unit Tests

```bash
python -m pytest tests/ -v
```

The test suite covers:

- Target shifting.
- Sequence construction.
- Incomplete sequence handling.
- Invalid-target masking.
- Weighted multi-head loss.
- Fully masked prediction heads.
- Gradient propagation.
- Auxiliary-head optimization.
- Causal attention behavior.

Current result:

```text
11 tests passed
```

### Test Base NTP

```bash
python -m scripts.test_ntp
```

### Test Standard MTP

```bash
python -m scripts.test_mtp
```

These smoke tests verify model output dimensions,
loss calculation, backward propagation, and GPU
memory usage before full training.

---

## 10. Training

All commands should be executed from the project root
with the virtual environment activated.

### 10.1 Base NTP — Pilot Training

```bash
python -m scripts.train --config configs/base_ntp.yaml --pilot
```

### 10.2 Standard MTP — Pilot Training

```bash
python -m scripts.train --config configs/standard_mtp.yaml --pilot
```

Pilot experiments use:

- 20 optimizer steps.
- A maximum of 50 validation batches.

They are intended to verify the training pipeline
before running full experiments.

### 10.3 Base NTP — Full Training

```bash
python -m scripts.train --config configs/base_ntp.yaml
```

### 10.4 Standard MTP — Full Training

```bash
python -m scripts.train --config configs/standard_mtp.yaml
```

Pilot and full training runs independently start from
the pretrained GPT-2 model.

Full training does not resume from pilot checkpoints.

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Sequence length | 128 |
| Micro-batch size | 2 |
| Gradient accumulation steps | 8 |
| Nominal effective batch size | 16 |
| Learning rate | 0.00005 |
| Weight decay | 0.01 |
| Optimizer | AdamW |
| Epochs | 1 |
| Precision | BF16 |
| Maximum gradient norm | 1.0 |
| Random seed | 42 |
| DataLoader workers | 0 |

Hyperparameters can be modified through the YAML
configuration files.

For controlled comparisons, shared experimental
settings should remain consistent across models.

---

## 11. Checkpoints

Training automatically saves model checkpoints
and training history.

### Base NTP

```text
checkpoints/base_ntp/full/epoch_1.pt
```

### Standard MTP

```text
checkpoints/standard_mtp/full/epoch_1.pt
```

### Pilot Checkpoints

```text
checkpoints/base_ntp/pilot/epoch_1.pt
checkpoints/standard_mtp/pilot/epoch_1.pt
```

Each checkpoint includes:

- Model state dictionary.
- Optimizer state dictionary.
- Training configuration.
- Global optimizer step.
- Training history.

Trained checkpoints are not included in the repository.

They can be generated by running the training commands.

---

## 12. Evaluation

### Evaluate Base NTP

```bash
python -m scripts.evaluate --config configs/base_ntp.yaml --checkpoint checkpoints/base_ntp/full/epoch_1.pt --split validation
```

### Evaluate Standard MTP

```bash
python -m scripts.evaluate --config configs/standard_mtp.yaml --checkpoint checkpoints/standard_mtp/full/epoch_1.pt --split validation
```

The evaluation pipeline reports:

- Cross-entropy loss.
- Perplexity.
- Top-1 token accuracy.
- Number of evaluated tokens.

For fair comparison, MTP evaluation uses only
the primary next-token prediction head.

### Metric Definitions

**Cross-Entropy Loss**

Measures the prediction error against the correct tokens.
Lower values indicate better performance.

**Perplexity**

```text
Perplexity = exp(Cross-Entropy Loss)
```

Lower values indicate lower model uncertainty.

**Token Accuracy**

```text
Accuracy = Correct Predictions / Valid Target Tokens
```

Higher values indicate better performance.

### Test-Set Evaluation

The test set is reserved for final evaluation after
model development and improvement selection.

When the experimental design is finalized, replace:

```bash
--split validation
```

with:

```bash
--split test
```

---

## 13. Model Comparison

### Compare Full Training Runs

```bash
python -m scripts.compare_models --mode full
```

### Compare Pilot Runs

```bash
python -m scripts.compare_models --mode pilot
```

### Explicit Model Selection

```bash
python -m scripts.compare_models --models base_ntp standard_mtp --mode full
```

The comparison script:

- Loads saved experimental metrics.
- Checks selected training-budget consistency fields.
- Generates comparison tables.
- Calculates relative performance differences.
- Produces PNG and SVG figures.

### Output Locations

Full training comparison:

```text
results/metrics/comparison/full/
```

Pilot comparison:

```text
results/metrics/comparison/pilot/
```

Generated comparison files:

```text
comparison.csv
comparison.md
relative_comparison.csv
```

Generated figures:

```text
results/figures/comparison/full/
results/figures/comparison/pilot/
```

Figures include:

- Validation loss.
- Perplexity.
- Token accuracy.
- Training time.
- Training throughput.
- Peak GPU memory.
- Model parameter count.

---

## 14. Experimental Results

### 14.1 Initial Validation Performance

Both models started with the same initial
main-head validation performance.

| Metric | Initial value |
|---|---:|
| Validation loss | 4.1244 |
| Perplexity | 61.8284 |
| Accuracy | 30.2977% |

### 14.2 Pilot Training Results

| Metric | Base NTP | Standard MTP |
|---|---:|---:|
| Optimizer steps | 20 | 20 |
| Training input tokens | 40,960 | 40,960 |
| Validation loss | 3.4980 | 3.7110 |
| Perplexity | 33.0494 | 40.8948 |
| Accuracy | 38.1797% | 35.6641% |
| Training time | 11.40 s | 12.52 s |
| Peak allocated memory | 2,560.12 MiB | 3,301.78 MiB |

### 14.3 Full Training Results

| Metric | Base NTP | Standard MTP |
|---|---:|---:|
| Parameters | 124,439,808 | 163,037,184 |
| Optimizer steps | 1,174 | 1,174 |
| Training input tokens | 2,403,584 | 2,403,584 |
| Validation tokens | 248,448 | 248,448 |
| Validation loss | **3.3860** | 3.4267 |
| Perplexity | **29.5465** | 30.7743 |
| Accuracy | **39.1337%** | 38.8411% |
| Training time | **628.68 s** | 721.43 s |
| Training throughput | **3,823.24 tokens/s** | 3,331.71 tokens/s |
| Peak allocated memory | **2,560.12 MiB** | 3,301.78 MiB |
| Peak reserved memory | **2,824 MiB** | 3,600 MiB |

### 14.4 Relative Comparison

Standard MTP compared with Base NTP:

| Metric | Relative difference |
|---|---:|
| Parameter count | +31.02% |
| Validation loss | +1.20% |
| Perplexity | +4.16% |
| Accuracy | -0.29 percentage points |
| Training time | +14.75% |
| Training throughput | -12.86% |
| Peak allocated memory | +28.97% |

### 14.5 Preliminary Findings

Both models improved after fine-tuning.

However, under the current experimental settings,
Standard MTP achieved slightly worse next-token
validation performance than Base NTP while requiring
additional parameters, training time, and GPU memory.

These findings motivate further investigation into
multi-token prediction design and optimization.

They do not establish that MTP is generally inferior
to NTP.

---

## 15. Reproducibility

The project uses:

- Fixed official dataset splits.
- A shared GPT-2 tokenizer.
- A shared pretrained starting point.
- Fixed random seeds.
- YAML-based experiment configurations.
- A shared training pipeline.
- A shared evaluation pipeline.
- Saved checkpoints.
- Raw experimental metrics.
- Independent checkpoint evaluation.

### Dataset Revision

The dataset revision used in the original experiments:

```text
b08601e04326c79dfdd32d625aee71d232d685c3
```

Dataset revision information is recorded in:

```text
configs/dataset_metadata.json
```

### Record Installed Dependencies

To record the installed package versions:

```bash
python -m pip freeze > requirements-experiment.txt
```

To record the installed PyTorch and CUDA versions:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda)"
```

The general requirements file improves installation
flexibility across different environments.

Exact reproduction requires verification of the original
package versions, model revision, dataset revision,
hardware, and experiment configurations.

Fixed seeds do not guarantee identical numerical
results across different hardware and software versions.

---

## 16. Troubleshooting

### CUDA Is Not Available

Check the installed PyTorch version and CUDA support:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

Install a compatible CUDA-enabled PyTorch build:

https://pytorch.org/get-started/locally/

### CUDA Out of Memory

Reduce the micro-batch size in the model configuration.

For example:

```yaml
training:
  batch_size: 1
  gradient_accumulation_steps: 16
```

Modify these fields inside the existing training section
rather than replacing the entire configuration.

This preserves the nominal effective batch size but
may change training performance and numerical behavior.

Document any configuration changes when reporting
experimental comparisons.

### BF16 Is Not Supported

Check GPU support:

```bash
python -c "import torch; print(torch.cuda.is_bf16_supported())"
```

A different precision setting may be required.

The current scripts must be checked for compatibility
before using an alternative precision.

### Pretrained Model Files Are Missing

```bash
python -m scripts.download_model
```

### Dataset Files Are Missing

```bash
python -m scripts.download_dataset
python -m scripts.prepare_data
```

### Checkpoint Files Are Missing

Generate the required checkpoint by training the model:

```bash
python -m scripts.train --config configs/base_ntp.yaml
```

or:

```bash
python -m scripts.train --config configs/standard_mtp.yaml
```

### Python Cannot Find the src Module

Ensure that the terminal is opened in the project root.

Use module syntax:

```bash
python -m scripts.train --config configs/base_ntp.yaml
```

### Dependency Conflicts

```bash
python -m pip check
```

If necessary, create a clean virtual environment
and reinstall the project dependencies.

---

## 17. Repository Storage Policy

The following files and directories are excluded
from version control:

- Virtual environments.
- Pretrained model weights.
- Raw datasets.
- Processed datasets.
- Trained model checkpoints.
- Python cache files.
- Temporary training files.

These files can be downloaded or regenerated
using the provided scripts.

The repository should include:

- Source code.
- Configuration files.
- Download scripts.
- Preprocessing scripts.
- Unit tests.
- Dependency requirements.
- Experimental metrics.
- Comparison figures.
- Research documentation.

---

## 18. Project Roadmap

### Phase One — Baseline and Standard MTP

- [x] Environment setup.
- [x] Pretrained GPT-2 download.
- [x] Dataset download.
- [x] Dataset preprocessing.
- [x] Data pipeline validation.
- [x] Base NTP implementation.
- [x] Standard MTP implementation.
- [x] Weighted loss implementation.
- [x] Shared training pipeline.
- [x] Shared evaluation pipeline.
- [x] Target shifting tests.
- [x] Masking tests.
- [x] Gradient flow tests.
- [x] Pilot experiments.
- [x] Full training experiments.
- [x] Independent checkpoint evaluation.
- [x] Experimental comparison.
- [x] Comparison figures.
- [ ] Complete literature review.
- [ ] Finalize the proposed improvement.
- [ ] Finalize the draft research paper.
- [ ] Complete repository submission.

### Phase Two — Improved MTP

- [ ] Implement the selected improvement.
- [ ] Test the improved architecture or training objective.
- [ ] Train the improved model.
- [ ] Perform controlled ablation studies.
- [ ] Compare all three models.
- [ ] Perform final test-set evaluation.
- [ ] Analyze experimental findings.
- [ ] Document limitations.
- [ ] Complete the final research paper.
- [ ] Prepare the final demonstration.

### Bonus — Inference Acceleration

- [ ] Select an independent inference acceleration method.
- [ ] Implement the selected method.
- [ ] Measure inference latency.
- [ ] Measure inference throughput.
- [ ] Measure GPU memory usage.
- [ ] Evaluate output quality or correctness.
- [ ] Compare accelerated and standard inference.
- [ ] Prepare the bonus demonstration.

---

## 19. Limitations

- Current experiments use one random seed.
- Current experiments use one training epoch.
- Equal training-token budgets do not imply equal
  computational costs.
- The auxiliary prediction head increases model size
  and training memory.
- Final test-set evaluation has not yet been performed.
- Improved MTP has not yet been implemented.
- Cross-platform training compatibility has not been
  fully tested.
- Exact pretrained model revision pinning requires
  further verification.
- The cause of the observed MTP performance difference
  has not yet been experimentally established.

---

## 20. References

1. Radford et al. (2019).
   Language Models are Unsupervised Multitask Learners.

2. Merity et al. (2017).
   Pointer Sentinel Mixture Models.

3. Gloeckle et al. (2024).
   Better & Faster Large Language Models via
   Multi-token Prediction.
   https://arxiv.org/abs/2404.19737

### Resources

- [PyTorch](https://pytorch.org/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Hugging Face Datasets](https://huggingface.co/docs/datasets/)
- [GPT-2 Small](https://huggingface.co/openai-community/gpt2)
- [WikiText Dataset](https://huggingface.co/datasets/Salesforce/wikitext)

---

## 21. Project Documentation

For detailed implementation history, design decisions,
experimental observations, and development milestones,
refer to:

[PROJECT_LOG.md](PROJECT_LOG.md)

This README provides installation and usage instructions,
while the project log documents the development process.

AI-assisted development was used during parts of the
implementation, debugging, and documentation process.

The project team is responsible for reviewing, testing,
understanding, and validating the final implementation.

---

## Quick Start

After installing Python, creating and activating the
virtual environment, and installing the appropriate
PyTorch build, execute the following commands:

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Check GPU
python -m scripts.check_gpu

# Download GPT-2
python -m scripts.download_model

# Test GPT-2
python -m scripts.test_model

# Download WikiText-2
python -m scripts.download_dataset

# Prepare dataset
python -m scripts.prepare_data

# Validate dataset
python -m scripts.test_data

# Run unit tests
python -m pytest tests/ -v

# Test Base NTP
python -m scripts.test_ntp

# Test Standard MTP
python -m scripts.test_mtp

# Run Base NTP pilot training
python -m scripts.train --config configs/base_ntp.yaml --pilot

# Run Standard MTP pilot training
python -m scripts.train --config configs/standard_mtp.yaml --pilot

# Train Base NTP
python -m scripts.train --config configs/base_ntp.yaml

# Train Standard MTP
python -m scripts.train --config configs/standard_mtp.yaml

# Evaluate Base NTP
python -m scripts.evaluate --config configs/base_ntp.yaml --checkpoint checkpoints/base_ntp/full/epoch_1.pt --split validation

# Evaluate Standard MTP
python -m scripts.evaluate --config configs/standard_mtp.yaml --checkpoint checkpoints/standard_mtp/full/epoch_1.pt --split validation

# Compare pilot experiments
python -m scripts.compare_models --mode pilot

# Compare full experiments
python -m scripts.compare_models --mode full
```

---

**Project Status:** Phase One technical implementation
and experimental comparison completed.

**Current Stage:** Literature review and improvement proposal.