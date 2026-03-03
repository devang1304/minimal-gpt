# Request for Proposal: minimal-gpt — A Verifiable GPT-2-Class Transformer Built From Scratch

## 1. Project Overview

This project delivers a from-scratch GPT-2-style transformer whose purpose is **demonstrable engineering credibility**: every architectural component hand-implemented in PyTorch, trained end-to-end, with retained evidence of the run. The system must transition from its current state — an instructional scaffold of docstrings and `NotImplementedError` stubs — to a working, tested, trained model. The architecture must prioritize **claim verifiability**: nothing may be stated publicly (resume, portfolio, LinkedIn) that is not reproducible from this repository and its artifacts.

## 2. Current State & Gap (audit, 2026-07-28)

- All 8 README checklist items unchecked; every core function raises `NotImplementedError` (model, tokenizer, training loop, generation, data prep).
- No dataset downloaded, no `train.bin`/`val.bin`, no checkpoints, no loss logs, no sample outputs, `notebooks/` empty.
- Single commit (2026-01-19). Target device is Apple-Silicon MPS throughout; **no DDP, Flash Attention, or mixed-precision code exists**, and MPS cannot support them.
- Well-written test suite exists (`tests/`) but fails against the stubs — it is the ready-made acceptance harness.
- Public claims currently outrun the repo: "124M parameters", "multi-GPU DDP", "Flash Attention", "mixed precision". The gap between claim and code is the primary risk this project must close.

## 3. Scope of Work

### Phase 1: Core Implementation (make the answer key yours)

**Objective:** Turn every stub into working code; the existing test suite is the acceptance gate.

**Requirements:**

- **Model Components:** Implement `LayerNorm`, `MLP`, `CausalSelfAttention` (manual QKV → mask → softmax path first), `Block`, and full `GPT` (embeddings, weight tying, init) in `model.py`. `tests/test_model.py` must pass.
- **Tokenizer:** Implement the character-level tokenizer (`tokenizer.py`); `tests/test_tokenizer.py` must pass. Then add a BPE path via `tiktoken` (already a declared dependency) so the word "tokenizer" survives scrutiny.
- **Data Pipeline:** `data/shakespeare/prepare.py` must download, encode, and emit `train.bin`/`val.bin`.
- **Training Loop:** Implement `get_batch`, `get_lr` (warmup + cosine decay), `estimate_loss`, and `train()` per the hints already written in `train.py`.
- **Generation:** Implement `GPT.generate` and `sample.py` (temperature + top-k).
- **From-Scratch Integrity:** `nanoGPT-master/` remains a reference answer key only. No wholesale copy-paste; each component is written against its docstring spec.

### Phase 2: Training Run & Retained Evidence

**Objective:** Produce the artifacts that make the project citable.

**Requirements:**

- **Baseline Run (MPS, ~10M params):** Train the default 6-layer/6-head/384-dim config on Shakespeare to a clearly converged val loss.
- **Artifact Retention:** Commit or release: final checkpoint (or a download link), loss curve (image or logged CSV), and ≥3 sample generations. An absent artifact is treated as an unmet requirement.
- **Walkthrough:** At least one notebook in `notebooks/` reproducing the advertised "educational walkthrough" (tokenize → forward pass → loss → generate).
- **README Truth Pass:** Check off checklist items only as they land; add a Results section with the real numbers.

### Phase 3: Scale Claim Reconciliation (choose exactly one path)

**Objective:** Make the public "124M / multi-GPU / Flash Attention / mixed precision" claim either true or retired.

- **Path A — Earn the claim:** Rent a multi-GPU CUDA instance (e.g., 2–8× A100/4090 spot). Add a device-aware training path: `torchrun` + `DistributedDataParallel`, `torch.autocast` (bf16) + `GradScaler` where applicable, and `F.scaled_dot_product_attention` (Flash) in the attention module. Write `config/train_gpt2_124m.py` (12/12/768). Pretrain on OpenWebText (or a stated subset) long enough to publish a defensible tokens/sec + MFU benchmark table and loss curve. Only then may the resume/portfolio wording stand.
- **Path B — Retire the claim:** Rescope all public wording (resume, portfolio site, LinkedIn) to the truthful artifact: "GPT-style transformer implemented from scratch and trained on Apple Silicon; architecture scales to GPT-2 124M via config." Delete unverifiable metrics ("35% cost reduction", "3.8× speedup") everywhere they appear.

## 4. Operational Requirements

- **Claim Audit:** Every quantitative public claim about this project must map to a file, commit, or artifact in the repo. Maintain the mapping in the README Results section.
- **Reproducibility:** A newcomer must be able to run `prepare.py → train.py → sample.py` from the README alone.
- **Test Gate:** `pytest` green is the merge bar for Phase 1; no checklist item is checked without its tests passing.

## 5. Technical Constraints

- **Stack:** Python, PyTorch ≥2.0, NumPy memmap data loading, pytest; `tiktoken` for BPE; matplotlib or wandb (optional) for loss curves.
- **Devices:** MPS for Phase 1–2 development; CUDA required for Phase 3 Path A (`torch.compile` and Flash paths are unavailable on MPS — do not fake them there).
- **Budget Note (Path A):** One short 124M pretraining run on spot GPUs is O($50–200); the benchmark table, not full convergence, is the deliverable.

## 6. Definition of Done

- [ ] All 8 README checklist items checked, with tests passing
- [ ] `train.bin`/`val.bin` reproducible via `prepare.py`
- [ ] One completed training run with checkpoint + loss curve + samples committed/linked
- [ ] One walkthrough notebook
- [ ] Phase 3 path chosen and executed; resume + portfolio + LinkedIn wording reconciled to reality
