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
mechanism this repository exists to demonstrate.

**This repo is split in two, on purpose.** [`model.py`](model.py), [`train.py`](train.py),
[`sample.py`](sample.py) and [`configurator.py`](configurator.py) contain the
architecture and nothing else — no `torch.compile`, no DDP, no mixed precision, no
fused-attention flag. Every optimization lives in [`optimizations/`](optimizations/)
instead, applied to the *same* model after construction rather than threaded through
it as a flag. `optimizations/model.py`'s `make_fast()` re-classes an already-built
model's attention modules in place — same weights, same object, only `forward()`
changes — which is what makes "one barebones, one optimized" an honest comparison
of the same trained model rather than two implementations that could quietly drift
apart. See [Barebones vs. optimizations](#barebones-vs-optimizations) below.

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
| Best validation loss | **1.4558** @ iter 1,750 | [`assets/log.csv`](assets/log.csv) |
| Loss at initialization | 4.2822 ≈ ln(65) = 4.174 | as expected for a uniform guess |
| Final train loss | 0.6209 @ iter 5,000 | overfit past 1,750 |
| Throughput | 56,532 tokens/sec | [`assets/bench_mps.csv`](assets/bench_mps.csv) |
| MFU | ~38–41% of the M2 Max's ~10.7 TFLOPS fp32 | [measured](#is-the-m2-max-actually-being-used) |
| Wall-clock | ~50 min for all 5,000 iterations | Apple M2 Max, 30-core GPU |
| Checkpoint | 129 MB with AdamW state; 43 MB weights-only | GitHub Release asset |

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
No, if I do not so.

Clown:
I do beseech you, sir; I am such contention
from his drum.

AUTOLYCUS:
Nay, it is not to be lord; he hath fond esteemed
to be seven for that daughter. What is't a commanding?
```

Speaker labels, blank-line separation and verse structure are learned from
characters alone — the model was never told that Shakespeare has speakers.

### Throughput

Measured with [`optimizations/bench.py`](optimizations/bench.py), which builds the
barebones `GPT` once and compares it against `make_fast()` applied to the same
weights — reporting every result against one explicitly named baseline. Apple
Silicon MPS, 6L/6H/384D, batch 64, context 256:

| attention | dtype | ms/iter | tokens/sec | speedup |
|---|---|---|---|---|
| manual | float32 | 464.0 | 35,307 | 1.00× (baseline) |
| sdpa | float32 | 486.7 | 33,664 | **0.95×** |

`F.scaled_dot_product_attention` is **8% slower than the hand-written path here**.
That is not a defect — SDPA is an API that dispatches to one of several backends, and
it selects the real FlashAttention kernel only on CUDA sm80+. On MPS it falls back to
a math backend with nothing to gain. This is exactly why the row is labelled `sdpa`
rather than `flash`, and why no Flash Attention speedup is claimed for Apple Silicon.

```bash
python -m optimizations.bench
```

### Is the M2 Max actually being used?

Yes — and the surprising part is that **nothing in `optimizations/` makes it
faster.** During training the GPU sits at 98–100% utilization (`ioreg -r -d 1 -w 0
-c AGXAccelerator | grep "Device Utilization"`), while the CPU idles around 80% —
which is correct, not a problem: the matmuls belong to the GPU. At 56.5k tokens/sec
that is ~4.0 TFLOPS against the 30-core M2 Max's ~10.7 TFLOPS fp32 peak, so **~38%
MFU** — in the same range nanoGPT reports for 124M on an A100 (~37%).

Every optimization measured on this machine, batch 64, 6L/6H/384D:

| configuration | tokens/sec | vs barebones |
|---|---|---|
| **manual attention, fp32 — the barebones path** | **60,826** | **1.00×** |
| manual attention, fp16 autocast | 60,975 | 1.00× |
| sdpa, fp32 | 55,622 | 0.91× |
| sdpa, fp16 autocast | 50,271 | 0.83× |
| manual attention, bf16 autocast | 43,015 | 0.71× |

fp16 buys *exactly nothing*, bf16 costs 29%, and SDPA costs 9%. A batch-size sweep
(32/64/128/256) plateaus at ~60k and degrades past 128, so the GPU is already
saturated at the default batch 64. The remaining gap to peak is the model being
small — at `n_embd=384` the matmuls cannot fill 30 GPU cores — not a
misconfiguration.

This is why `train.py` *refuses* `--dtype=bfloat16` off CUDA instead of quietly
accepting it: measurement shows that on Apple Silicon the honest number for
"mixed precision" would have been **negative**. The `optimizations/` layer is a
set of CUDA optimizations, and this table is the evidence for saying so rather
than assuming it.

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
| `model.py` | 146 | 221 |
| barebones pipeline: model + train + sample + config + data prep | **438** | 586 |
| tokenizer (character + from-scratch BPE) | 123 | — (imports tiktoken) |
| `optimizations/` (DDP + bf16 + compile + fused attention + bench) | 487 | — |

DDP, `torch.compile`, autocast, `GradScaler` and MFU tracking are not smaller
here — they are entirely absent, living instead in `optimizations/`, which turns
out to be roughly the same size as the whole barebones pipeline it optimizes. The
tokenizer line is listed separately because nanoGPT contains no tokenizer
implementation to compare against. `tools/loc.py` uses only the standard library,
so the numbers need not be taken on trust:

```bash
python tools/loc.py model.py train.py sample.py configurator.py data/shakespeare/prepare.py
python tools/loc.py optimizations/model.py optimizations/train.py optimizations/bench.py
```

## Implementation Progress

- [x] Tokenizer — character-level, plus BPE from scratch
- [x] Embeddings — token + position, weight-tied to the LM head
- [x] Self-Attention — manual QKV → mask → softmax (fused path: `optimizations/`)
- [x] MLP Block
- [x] Transformer Block — pre-norm, residual
- [x] Full GPT Model
- [x] Training Loop — warmup/cosine LR, grad clipping, accumulation, checkpointing
- [x] Generation — temperature + top-k

## Tests

Two separate gates, matching the barebones/optimizations split:

```bash
python -m pytest                     # 96 tests — the architecture, gates every change
python -m pytest optimizations/tests # 31 tests — the scale layer, gates that separately
```

The suite that ships with the scaffold covers the model's shapes; these were added
to cover what it does not.

- `tests/test_train.py` — LR schedule boundaries, batching and the uint16→int64
  cast, weight tying, generation past the context window, the configurator, and
  `test_no_scale_config_in_barebones_train` — a standing check that `use_flash`,
  `dtype`, `compile_model` and `promised_flops` never creep back into `model.py`
  or `train.py`.
- `tests/test_bpe.py` — **given GPT-2's own merge table, our `encode()` reproduces
  tiktoken's output token-for-token** on unicode, emoji, source code, contractions
  and 20,000 characters of Shakespeare. Anyone can write a tokenizer that
  round-trips its own output; matching a reference implementation exactly is what
  demonstrates the algorithm is right.
- `test_single_file_matches_modules` — `gpt.py` was written and trained first, and
  the modules were factored out of it. This asserts both still produce
  bit-identical weights from the same seed and identical loss trajectories under
  training, so "factored from `gpt.py`" is a property of the code rather than a
  claim about history.
- `optimizations/tests/test_scale.py` — `make_fast()`'s fused attention path must
  produce identical logits **and identical gradients** to the manual path; the
  124M parameter count is asserted arithmetically; DDP runs end to end on two
  gloo ranks; and `optimizations/train.py` is driven under `compile_model=True`
  to prove the checkpoint it writes is loadable, since `torch.compile` and DDP
  both prefix `state_dict` keys.
- `optimizations/tests/test_bench.py` — pins what `optimizations/bench.py`
  reports: the vocabulary and parameter count it benchmarks, that resolution is
  independent of the working directory, that the speedup baseline is named, and
  that a single process never labels its rows as multiple.

Tests here are written so they fail when the thing they guard is reverted — the
regression tests above were checked that way, because a test that passes against
the bug is worse than no test.

Note that `tests/test_attention.py` imports nothing from this project — it is a
pedagogical derivation of attention from raw tensor ops and passes against empty
stubs. It is documentation, not a gate.

## Scaling to GPT-2 124M

`optimizations/config/train_gpt2_124m.py` is 12 layers / 12 heads / 768 dims,
context 1024, vocabulary 50304 (50257 padded to a multiple of 64 for tensor
cores) — **124,373,760 parameters** total, 123,587,328 excluding position
embeddings, asserted in `optimizations/tests/test_scale.py`. It is the *same*
`model.py` as the Shakespeare run — only depth/width, the tokenizer, and the
`optimizations/` layer wrapped around it change.

```bash
torchrun --standalone --nproc_per_node=8 -m optimizations.train \
    optimizations/config/train_gpt2_124m.py
```

`DistributedDataParallel`, bf16 `autocast`, fused attention (via `make_fast()`),
gradient accumulation — none of it touches `model.py`. That separation is enforced
by `test_flash_matches_manual`: `optimizations/model.py` never redefines the
architecture, it only reclasses an already-built model's attention modules.

**CUDA required.** bf16 and FlashAttention do not exist on MPS, and
`optimizations/train.py` *refuses* `--dtype=bfloat16` off CUDA rather than
silently running float32 and letting the run be reported as mixed precision
(`test_low_precision_refused_off_cuda`).

What is verified locally, without a GPU:

- fused vs manual attention produce identical logits and gradients (the same
  property [measured live](#throughput) on this machine's MPS)
- 124M parameter count
- DDP end to end on two gloo ranks: accumulation divided by world size, rank-0-only
  logging and checkpointing, and checkpoints free of `module.` prefixes so
  `sample.py` can load them
- the benchmark harness itself, including a collective skip/abort path so one
  rank OOMing under DDP can't desync the group into a fabricated row or a deadlock

What is **not yet measured**, and is therefore not claimed anywhere: multi-GPU
throughput, bf16 speedup, FlashAttention speedup, MFU, and any OpenWebText loss.
Those require the rented multi-GPU run. Until `optimizations/bench.py` produces
those rows on real hardware, no number for them appears in this README or
anywhere else.

## Barebones vs. optimizations

| | barebones (repo root) | optimizations (`optimizations/`) |
|---|---|---|
| Attention | manual matmul only | `make_fast()`: same weights, fused kernel |
| Precision | float32 only | bf16 `autocast` + `GradScaler` (CUDA) |
| Parallelism | single process | `DistributedDataParallel` |
| Compilation | none | `torch.compile` |
| Config flags for any of the above | **zero** | `dtype`, `compile_model`, DDP env vars |
| Proof of equivalence | — | `test_flash_matches_manual`, `test_flash_gradients_match_manual` |

Neither side is a special case of the other in the code: `optimizations/model.py`
imports `CausalSelfAttention` from the root `model.py` and subclasses it, rather
than `model.py` importing anything back. Delete the `optimizations/` directory
entirely and the barebones repo still trains, samples, and passes its own test
suite unchanged — that's the check that the split is real, not cosmetic.

## Project Structure

```
minimal-gpt/
├── gpt.py                    # the whole GPT in one file, 227 lines, no imports from here
├── model.py                  # GPT model definition -- zero optimization flags
├── train.py                  # training loop -- single process, float32 only
├── sample.py                 # text generation
├── tokenizer.py               # character-level + BPE from scratch
├── configurator.py            # config files and --key=value overrides
├── config/
│   └── train_shakespeare.py   # the barebones config
├── data/shakespeare/           # dataset preparation
├── notebooks/                  # educational walkthrough
├── tools/                       # loc.py, plot_loss.py
├── tests/                       # 96 tests -- the architecture gate
└── optimizations/                # every optimization, applied after the fact
    ├── model.py                    # make_fast(): fused attention via re-classing
    ├── train.py                     # DDP + bf16 autocast + torch.compile + MFU
    ├── bench.py                      # throughput harness with a named baseline
    ├── config/train_gpt2_124m.py      # the CUDA-only scale config
    ├── data/openwebtext/               # OpenWebText prep, for the 124M run only
    └── tests/                            # 31 tests -- the scale-layer gate
```

## Reference

[nanoGPT](../nanoGPT-master/README.md) was used as an answer key to check work
against, not to copy from. The module layout here is deliberately flat
(`self.wte`, `self.wpe`, `self.blocks`) where nanoGPT nests them in an
`nn.ModuleDict`, so its `GPT.__init__` cannot be dropped in — `get_num_params`
reads `self.wpe.weight` directly.
