# Minimal GPT

A GPT-2-style transformer implemented from scratch in PyTorch and trained end to end,
built so that **every claim below is reproducible from this repository**.

A GPT is one function — `(token ids) → P(next token)` — fit by minimizing the
cross-entropy of next-token prediction. Nothing else is essential. Each component
exists only to make that one function learnable:

| # | Irreducible need | Component |
|---|---|---|
| 1 | Text is not numbers | `stoi`/`itos`, or learned BPE merges |
| 2 | Integers have no geometry | `wte` token embedding |
| 3 | Attention is permutation-invariant | `wpe` position embedding |
| 4 | **Tokens must communicate — and only here** | **`CausalSelfAttention`** |
| 5 | Each token needs private compute | `MLP`, 4× expansion |
| 6 | Depth must stay trainable | `Block` × N, residual + pre-LayerNorm |
| 7 | Vectors back to token space | `lm_head`, weight-tied to `wte` |
| 8 | It must be fit | cross-entropy + AdamW + warmup/cosine + clipping |
| 9 | It must be used | autoregressive sampling, temperature + top-k |

Step 4 is the whole atom. Every other operation acts on one position at a time;
attention is the only place information crosses positions. The causal mask is why
all `T` positions train from a single forward pass instead of one at a time — that,
not the arithmetic, is why transformers displaced RNNs.

The attention path is written out by hand — `matmul → scale → mask → softmax →
matmul`. `F.scaled_dot_product_attention` would be one faster line, but it hides the
mechanism this repository exists to demonstrate. The fused path is opt-in
(`use_flash`) and [measured](#throughput), never assumed.

## Quick Start

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
python data/shakespeare/prepare.py
```

```bash
python train.py config/train_shakespeare.py
```

```bash
python sample.py --out_dir=out-shakespeare --start="ROMEO:"
```

Requires Python ≤3.13 (PyTorch has no 3.14 wheels yet). Trains on Apple Silicon
(MPS), CUDA, or CPU — the device is detected, and falls back rather than crashing.

## Results

Trained on Tiny Shakespeare (1,115,394 characters, 65-character vocabulary), 6
layers / 6 heads / 384 dims, context 256, **10,646,784 parameters**, on Apple
Silicon MPS in float32.

| Metric | Value | Evidence |
|---|---|---|
| Best validation loss | **1.4610** @ iter 1,750 | [`assets/log.csv`](assets/log.csv) |
| Loss at initialization | 4.2822 ≈ ln(65) = 4.174 | as expected for a uniform guess |
| Final train loss | 0.6204 @ iter 5,000 | overfit past 1,750 |
| Throughput | 35,307 tokens/sec | [`assets/bench_mps.csv`](assets/bench_mps.csv) |
| Checkpoint | 131 MB with AdamW state; 45 MB weights-only | GitHub Release asset |

![loss curve](assets/loss_curve.png)

**The validation curve turns upward at iter 1,750 while training loss keeps
falling.** That is overfitting on a 1 MB corpus, not a bug, and it is reported rather
than cropped: `always_save_checkpoint = False`, so the retained checkpoint is the
iter-1,750 model, not the final one. Training the remaining 3,250 iterations made the
model measurably worse.

Sample output — 4 generations at temperature 0.8, top-k 200, in
[`assets/samples.txt`](assets/samples.txt):

```
ROMEO:
How now, my lord? thou shalt die?

POLIXENES:
Thou dost make summer it. For the greater
That I see thee cannot be at home.

CORIOLANUS:
I am so sure to his majesty.
```

Speaker labels, blank-line separation and verse structure are learned from
characters alone — the model was never told that Shakespeare has speakers.

### Throughput

Measured with [`bench.py`](bench.py), which reports every result against one
explicitly named baseline. Apple Silicon MPS, 6L/6H/384D, batch 64, context 256:

| attention | dtype | ms/iter | tokens/sec | speedup |
|---|---|---|---|---|
| manual | float32 | 464.0 | 35,307 | 1.00× (baseline) |
| sdpa | float32 | 486.7 | 33,664 | **0.95×** |

`F.scaled_dot_product_attention` is **5% slower than the hand-written path here**.
That is not a defect — SDPA is an API that dispatches to one of several backends, and
it selects the real FlashAttention kernel only on CUDA sm80+. On MPS it falls back to
a math backend with nothing to gain. This is exactly why the row is labelled `sdpa`
rather than `flash`, and why no Flash Attention speedup is claimed for Apple Silicon.

### Line count

The complete model, training loop, tokenizer and sampler in one self-contained file
with no repository imports is [`gpt.py`](gpt.py) — **227 lines of code**, excluding
comments, docstrings and blanks. Measure it yourself:

```bash
python tools/loc.py gpt.py
```

| | this repo | nanoGPT |
|---|---|---|
| whole GPT in one file (`gpt.py`) | **227** | — |
| `model.py` | 156 | 221 |
| pipeline: model + train + sample + config + data prep (both with DDP) | 486 | 586 |
| tokenizer (character + from-scratch BPE) | 120 | — (imports tiktoken) |

The modular pipeline is larger than `gpt.py` because it adds a config system,
memory-mapped data loading, checkpointing, CSV logging, distributed training and a
CLI — engineering `gpt.py` deliberately omits. The tokenizer line is listed
separately because nanoGPT contains no tokenizer implementation to compare against.
`tools/loc.py` uses only the standard library, so the numbers need not be taken on
trust.

## Implementation Progress

- [x] Tokenizer — character-level, plus BPE from scratch
- [x] Embeddings — token + position, weight-tied to the LM head
- [x] Self-Attention — manual QKV → mask → softmax, with opt-in fused path
- [x] MLP Block
- [x] Transformer Block — pre-norm, residual
- [x] Full GPT Model
- [x] Training Loop — warmup/cosine LR, grad clipping, accumulation, checkpointing
- [x] Generation — temperature + top-k

## Tests

```bash
python -m pytest
```

**98 tests.** The suite that ships with the scaffold covers the model's shapes;
these were added to cover what it does not.

- `tests/test_train.py` — LR schedule boundaries, batching and the uint16→int64
  cast, weight tying, generation past the context window, the configurator.
- `tests/test_bpe.py` — **given GPT-2's own merge table, our `encode()` reproduces
  tiktoken's output token-for-token** on unicode, emoji, source code, contractions
  and 20,000 characters of Shakespeare. Anyone can write a tokenizer that
  round-trips its own output; matching a reference implementation exactly is what
  demonstrates the algorithm is right.
- `tests/test_scale.py` — the fused attention path must produce identical logits
  **and identical gradients** to the manual path; the 124M parameter count is
  asserted arithmetically; DDP runs end to end on two gloo ranks.
- `test_single_file_matches_modules` — `gpt.py` was written and trained first, and
  the modules were factored out of it. This asserts both still produce
  bit-identical weights from the same seed and identical loss trajectories under
  training, so "factored from `gpt.py`" is a property of the code rather than a
  claim about history.

Note that `tests/test_attention.py` imports nothing from this project — it is a
pedagogical derivation of attention from raw tensor ops and passes against empty
stubs. It is documentation, not a gate.

## Scaling to GPT-2 124M

`config/train_gpt2_124m.py` is 12 layers / 12 heads / 768 dims, context 1024,
vocabulary 50304 (50257 padded to a multiple of 64 for tensor cores) —
**124,373,760 parameters** total, 123,587,328 excluding position embeddings,
asserted in `tests/test_scale.py`.

```bash
torchrun --standalone --nproc_per_node=8 train.py config/train_gpt2_124m.py
```

The systems layer — `DistributedDataParallel`, bf16 `autocast`, fused attention,
gradient accumulation — **changes zero lines of the attention math**. That separation
is enforced by `test_flash_matches_manual`.

**CUDA required.** bf16 and FlashAttention do not exist on MPS, and `train.py`
*refuses* `--dtype=bfloat16` off CUDA rather than silently running float32 and
letting the run be reported as mixed precision (`test_low_precision_refused_off_cuda`).

What is verified locally, without a GPU:

- fused vs manual attention produce identical logits and gradients
- 124M parameter count
- DDP end to end on two gloo ranks: accumulation divided by world size, rank-0-only
  logging and checkpointing, and checkpoints free of `module.` prefixes so
  `sample.py` can load them
- the benchmark harness itself

What is **not yet measured**, and is therefore not claimed anywhere: multi-GPU
throughput, bf16 speedup, FlashAttention speedup, MFU, and any OpenWebText loss.
Those require the rented multi-GPU run. Until `bench.py` produces those rows on real
hardware, no number for them appears in this README or anywhere else.

## Project Structure

```
minimal-gpt/
├── gpt.py            # the whole GPT in one file, 226 lines, no imports from here
├── model.py          # GPT model definition
├── train.py          # training loop (single-process and DDP)
├── sample.py         # text generation
├── tokenizer.py      # character-level + BPE from scratch
├── bench.py          # throughput/MFU harness with a named baseline
├── configurator.py   # config files and --key=value overrides
├── config/           # training configurations
├── data/             # dataset preparation
├── notebooks/        # educational walkthrough
├── tools/            # loc.py, plot_loss.py
└── tests/            # 98 tests
```

## Reference

[nanoGPT](../nanoGPT-master/README.md) was used as an answer key to check work
against, not to copy from. The module layout here is deliberately flat
(`self.wte`, `self.wpe`, `self.blocks`) where nanoGPT nests them in an
`nn.ModuleDict`, so its `GPT.__init__` cannot be dropped in — `get_num_params`
reads `self.wpe.weight` directly.
