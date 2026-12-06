<div align="center">

# GPT from Scratch: End-to-End LLM Pretraining Pipeline

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-BF16-ee4c2c.svg)
![CUDA](https://img.shields.io/badge/Training-CUDA-76B900.svg)
![Architecture](https://img.shields.io/badge/Architecture-GPT-8A2BE2.svg)

### *Building language models from raw text to pretrained checkpoints*

[Overview](#overview) · [Architecture](#architecture) · [Data Pipeline](#data-pipeline) · [Training](#training) · [Results](#experimental-results) · [Quick Start](#quick-start)

</div>

---

## Overview

An end-to-end 1 Billion Parameters GPT  language model pretraining project built in PyTorch, covering text preprocessing, tokenizer training, binary dataset preparation, autoregressive language modeling, optimization, validation, and checkpointing.

The updated training pipeline uses **BF16 mixed precision**, document-boundary-aware target masking, large effective batches through gradient accumulation, fused AdamW, and a three-phase learning rate schedule. It is designed for learning and experimentation with techniques used in modern LLM pretraining.

### Project Status — Proof of Concept

The core pretraining scripts form the engineering foundation for a future production-grade LLM. The initial run validates end-to-end integration and early learning before scaling; the implementation uses production-relevant techniques without claiming production-scale training or readiness.

```mermaid
flowchart LR
    A[Raw text corpus] --> B[Preprocessing]
    B --> C[BPE tokenization]
    C --> D[DataTrove binary shards]
    D --> E[Train and validation loaders]
    E --> F[GPT pretraining]
    F --> G[Validation and metrics]
    G --> H[Best model checkpoint]
```

| 11 transformer layers | 32,768 vocabulary | 512 context length | BF16 training |
| :---: | :---: | :---: | :---: |
| 768 embedding dimension | 6 attention heads | 524,288 nominal tokens/update | Fused AdamW |

## Architecture

### Model configuration

The following configuration is instantiated by the current single-GPU training entry point, `train_exp_no_ddp.py`.

| Component | Configuration |
| --- | ---: |
| Architecture | GPT-style autoregressive language model |
| Transformer layers | 11 |
| Attention heads | 6 |
| Embedding dimension | 768 |
| Attention head dimension (768 / 6) | 128 |
| Feed-forward dimension | 3,072 |
| Vocabulary size | 32,768 |
| Configured context length | 512 tokens |
| Dropout | 0.0 |
| Training objective | Next-token cross-entropy |

The model implementation is imported from `model_GPT.py`. The trainer computes the actual parameter count at runtime rather than relying on a hard-coded estimate.

### Autoregressive language modeling

The model receives input tokens and position IDs. Targets are formed by shifting the token sequence by one position. The training objective is to predict the next token conditioned on its preceding context.

## Data Pipeline

### Tokenization and binary storage

- Custom Byte Pair Encoding (BPE) tokenization is part of the project's preprocessing pipeline.
- The current trainer expects a vocabulary of 32,768 tokens.
- Tokenized documents are stored in DataTrove `.ds` binary shards using two bytes per token.
- `DatatroveFolderDataset` reads shards recursively from separate training and validation directories and returns token IDs together with position IDs.

### Document-boundary-aware training

Mask targets at document starts to avoid predicting the first token of an unrelated document:

```python
x = input_ids[:, :-1]
y = input_ids[:, 1:].clone()
pos = positions[:, :-1]
tgt_pos = positions[:, 1:]
y[tgt_pos == 0] = -100
```

Cross-entropy uses `ignore_index=-100`; position IDs are passed to the model. Target masking alone does not guarantee document-isolated attention.

### Efficient data loading

- Shuffled training batches; unshuffled validation batches.
- Two persistent workers, prefetch factor of two, pinned memory and non-blocking CUDA transfers for tokens, targets and positions.
- Infinite iteration by restarting exhausted loaders, avoiding `cycle()` batch caching.

## Training

### BF16 mixed precision

CUDA BF16 autocast for training and evaluation, FP32 parameters and validation cross-entropy, with `GradScaler` disabled (no dynamic scaling or overflow-based step skipping) given BF16's wider exponent range than FP16.

### Gradient accumulation

A micro-batch of four sequences is processed at a time. The effective batch size is configurable through `max_batch_size` and the world size.

```text
Gradient accumulation steps = effective batch size / (micro-batch size × world size)
                            = 1,024 / (4 × 1)
                            = 256

Nominal tokens per optimizer update = 1,024 × 512
                                    = 524,288
```

Each micro-batch loss is divided by the accumulation count before backpropagation. After 256 micro-steps, gradients are clipped and the optimizer performs one update. This allows a large effective batch without requiring the entire batch to reside in GPU memory simultaneously.

### Optimizer and stability

- Fused AdamW on CUDA, with betas `(0.9, 0.95)` and decoupled weight decay of `0.1`.
- Global gradient-norm clipping at `1.0` before the optimizer update.
- Per-update learning rate adjustment.
- Optional `torch.compile()` hook, currently commented out in the supplied script.

### Three-phase learning rate schedule

The current scheduler replaces cosine annealing with linear warmup, a constant learning rate plateau, and linear warmdown.

| Phase | Current configuration |
| --- | --- |
| Linear warmup | First 100 steps |
| Constant learning rate | Peak LR of `1.5e-3` until step 826 (inclusive) |
| Linear warmdown | Final 65% of the configured schedule |
| Minimum learning rate | `7.5e-5` at the schedule endpoint |

The loop runs through step 2,359 (zero-indexed), so the last scheduled learning rate is slightly above the endpoint minimum.

### Training configuration reference

| Hyperparameter | Value |
| --- | ---: |
| Micro-batch size | 4 |
| Effective global batch size | 1,024 sequences |
| Gradient accumulation steps | 256 |
| Configured sequence length | 512 |
| Nominal tokens per optimizer step | 524,288 |
| Total optimizer iterations | 2,360 |
| Nominal total training token budget | 1,237,319,680 (~1.24B) |
| Peak learning rate | `1.5e-3` |
| Minimum learning rate | `7.5e-5` |
| Warmup iterations | 100 |
| Warmdown ratio | 0.65 |
| Optimizer | Fused AdamW |
| AdamW betas | (0.9, 0.95) |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |
| Mixed precision | BF16 |
| DataLoader workers | 2 |
| Prefetch factor | 2 |
| Evaluation interval | 10 iterations |
| Device / world size | `cuda:0` / 1 |

The token budget is calculated using the trainer's nominal token counter, not a measured number of unique corpus tokens or non-masked targets. It is a configured budget, not a claim that all 2,360 iterations have been completed.

### Parallelism

The supplied entry point is the **single-GPU, non-DDP** variant. Its batch-size arithmetic includes world size, but the script fixes that value to one and does not initialize a distributed process group or wrap the model in DistributedDataParallel.

### Monitoring, validation and checkpointing

| Metric / feature | Implementation |
| --- | --- |
| Per-iteration training loss | Loss of the final micro-batch before accumulation scaling |
| Average training loss | Accumulated micro-batch losses averaged across logged optimizer iterations |
| Validation loss | Summed cross-entropy divided by the number of non-ignored target tokens |
| Validation frequency | Every 10 iterations after step 0 |
| Learning rate | Logged at validation intervals |
| Model FLOPs utilization (MFU) | Approximate `6 × parameters × nominal tokens / step time`, normalized by a configured 9 TFLOP/s reference |
| Tokens processed | Running nominal token counter |
| Best checkpoint | Model and optimizer state dictionaries saved when validation loss improves |

MFU is an estimate rather than a measured hardware counter; the theoretical throughput reference should be adjusted for the actual accelerator and precision. The checkpoint is intended for saving the best model and optimizer state, not exact replay of the training run, since iteration, RNG and iterator states are not saved.

---

## Experimental Results

### Proof-of-concept pretraining run

This first ~500-iteration run validates the core scripts for a future production-grade LLM: end-to-end data loading and batching, forward/backward passes, gradient accumulation, optimizer updates, LR scheduling, validation, checkpointing and early learning behavior. It is neither production-scale pretraining nor a final model-quality benchmark; its peak LR (`3e-4`) and warmup (200 iterations) differ from the current 2,360-iteration configuration.

### Pretraining loss

<div align="center">
  <img src="Assets/exact_pretraining_loss.png" alt="Training loss, averaged training loss and validation loss over approximately 500 iterations" width="900">
</div>

The training loss begins near 10.9 and declines steadily. Near the end of the plotted run, average training loss is approximately 3.9 and validation loss is approximately 4.0. Their close trajectories suggest no pronounced train-validation divergence during the observed interval.

The figure includes per-step training loss, logged average training loss, and validation loss recorded every ten steps.

### Validation perplexity

<div align="center">
  <img src="Assets/exact_validation_perplexity.png" alt="Validation perplexity decreasing over approximately 500 training iterations" width="900">
</div>

Perplexity is derived from the validation cross-entropy using:

$$\mathrm{PPL} = \exp(\mathcal{L}_{\mathrm{val}})$$

Validation perplexity falls from approximately 8,700 at the first recorded evaluation to roughly 50–55 near the end of the experiment, reflecting improved next-token prediction on the validation set.

### Learning rate schedule (plotted experiment)

<div align="center">
  <img src="Assets/exact_learning_rate.png" alt="Learning rate increasing linearly to 0.0003 at iteration 200 and remaining constant through the observed run" width="900">
</div>

The logged learning rate increases linearly to `3e-4` at iteration 200 and remains constant through the final plotted measurements. No warmdown is visible in this experimental window.

### Experiment summary

| Metric | Observed value |
| --- | ---: |
| Plotted training duration | ~500 iterations |
| Initial per-step training loss | ~10.9 |
| Final logged average training loss | ~3.9 |
| Final logged validation loss | ~4.0 |
| Initial recorded validation perplexity | ~8,700 |
| Final recorded validation perplexity | ~50–55 |
| Plotted peak learning rate | `3e-4` |
| Plotted warmup | ~200 iterations |

Values are approximate readings from the supplied plots, not exact metrics extracted from raw logs. The full experimental configuration, hardware, throughput, and achieved MFU were not provided with these figures.

### Interpretation and limitations

Declining training/validation loss and perplexity, closely tracking loss curves and the expected LR warmup/plateau indicate successful early optimization without pronounced train-validation divergence. This supports refining, testing and scaling the core scripts, but does not establish full convergence, downstream performance, distributed scalability, fault tolerance or production readiness.

---

## Quick Start

### Prerequisites

- Python environment with a CUDA-enabled PyTorch installation supporting BF16 autocast and fused AdamW.
- NumPy and DataTrove.
- A compatible CUDA GPU.
- The project's `model_GPT.py` implementation and prepared DataTrove training and validation shards.

Install dependencies in an environment with a compatible CUDA-enabled PyTorch build:

```bash
pip install numpy datatrove
```

### Configure data paths

The trainer reads `paths.txt` from the same directory as the script. It uses the second line as the tokenized dataset root and the fourth line as the checkpoint output directory. Preserve the other lines if they are used by the preprocessing pipeline.

The dataset root must contain:

```text
<dataset_root>/
├── output_train/
│   └── ... .ds shards
└── output_test/
    └── ... .ds shards
```

### Start pretraining

```bash
python train_exp_no_ddp.py
```

The best checkpoint is saved as `best_model.pt` in the configured output directory.

---

## Roadmap — Next Phase

- [ ] Fully Sharded Data Parallel 2 (FSDP2)
- [ ] Tensor Parallelism (TP)
- [ ] 2D parallelism (FSDP2 + TP) for scalable multi-GPU pretraining

---

## Implementation Highlights

- End-to-end language model pretraining with a custom tokenizer and binary dataset pipeline.
- BF16 autocast and fused AdamW for CUDA training.
- Position-aware batches and document-boundary target masking.
- Large effective batches using gradient accumulation.
- Linear warmup, constant LR plateau and linear warmdown.
- Iterator-based data streaming without retaining an entire epoch in memory through `cycle()`.
- Token-weighted validation and best-checkpoint selection.
- Empirical loss, perplexity and learning rate visualizations.

## Acknowledgments

The project's tokenizer pipeline builds on ideas and code adapted from [Karpathy's nanochat](https://github.com/karpathy/nanochat). Training uses [PyTorch](https://github.com/pytorch/pytorch) and [DataTrove](https://github.com/huggingface/datatrove).

---

<div align="center">

**Built for LLM systems engineering, experimental validation, and understanding modern pretraining from the ground up.**

</div>
