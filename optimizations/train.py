"""
Optimizations: distributed, mixed-precision, compiled training
================================================================

Same architecture as the root train.py -- same GPT class, same get_batch, same
LR schedule shape -- but wrapped for scale: DistributedDataParallel across
processes, bf16 autocast, torch.compile, and fused attention (via
optimizations.model.make_fast).

    python -m optimizations.train optimizations/config/train_gpt2_124m.py
    torchrun --standalone --nproc_per_node=8 -m optimizations.train \
        optimizations/config/train_gpt2_124m.py

None of this changes what the model computes: make_fast() is proven numerically
identical to the manual path (optimizations/tests/), and DDP/autocast/compile are
wrappers around the same forward pass, not a different one. This file exists
because those wrappers, once threaded through train.py as flags, made it stop
reading as "the architecture" -- see the project README for why that separation
matters.

Run this ONLY on CUDA; MPS cannot do bf16 autocast or a true fused kernel, and
this file refuses to fake it (see the dtype assertion in train()).
"""

import csv
import math
import os
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch

_OPTIMIZATIONS_ROOT = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_OPTIMIZATIONS_ROOT)
sys.path.insert(0, _REPO_ROOT)

from configurator import apply_overrides, device_type_of, read_vocab_size, resolve_device  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402
from optimizations.model import estimate_mfu, make_fast  # noqa: E402
from train import get_batch  # noqa: E402

# ============================================================================
# CONFIGURATION
# ============================================================================

out_dir = 'out'
eval_interval = 250
log_interval = 10
eval_iters = 200
always_save_checkpoint = False

dataset = 'shakespeare'
batch_size = 64
block_size = 256
gradient_accumulation_steps = 1  # divided by world size under DDP

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2
bias = False

max_iters = 5000
learning_rate = 1e-3
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0

warmup_iters = 100
lr_decay_iters = None  # None == decay over max_iters, so --max_iters still anneals
min_lr = 1e-4

device = 'cuda'  # this file targets CUDA; MPS refuses dtype != float32 below
dtype = 'bfloat16'  # 'float32' | 'bfloat16' | 'float16'
compile_model = True
seed = 1337
# Accelerator peak FLOPs/s, for the MFU column. 0 disables it rather than
# reporting a number against a made-up denominator. A100 bf16 = 312e12.
promised_flops = 0.0


def get_lr(iter_num: int) -> float:
    """Same warmup+cosine schedule as train.get_lr -- duplicated, not imported.

    train.get_lr reads warmup_iters/lr_decay_iters/etc from train.py's OWN
    module globals (that is how a script with no class and no config object
    gets its settings), so importing the function would still read train.py's
    values, not this file's. Reaching into another module's globals to
    reconfigure it would be worse than the 10 lines repeated here.
    """
    horizon = lr_decay_iters if lr_decay_iters is not None else max_iters
    if iter_num < warmup_iters:
        return learning_rate * (iter_num + 1) / warmup_iters
    if iter_num >= horizon or horizon <= warmup_iters:
        return min_lr
    decay_ratio = (iter_num - warmup_iters) / (horizon - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, eval_iters, batch_size, block_size,
                  device, ctx) -> dict:
    """Same as train.estimate_loss, plus the autocast context.

    Duplicated rather than imported: unlike get_lr, this reads no module
    globals, but giving train.py's copy a ctx parameter -- even one that
    defaults to a no-op -- would leak an autocast/mixed-precision concept into
    the one file that is supposed to know nothing about it.
    """
    model.eval()
    out = {}
    for split, data in (('train', train_data), ('val', val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train():
    """Distributed, mixed-precision, compiled training loop."""
    global device, gradient_accumulation_steps

    # ---- Distributed setup -------------------------------------------------
    # torchrun sets RANK/LOCAL_RANK/WORLD_SIZE; its absence means single process.
    ddp = int(os.environ.get('RANK', -1)) != -1
    if ddp:
        from torch.distributed import init_process_group
        # nccl for GPUs; gloo makes the same code path testable on CPU
        init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo')
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        if torch.cuda.is_available():
            device = f'cuda:{ddp_local_rank}'
            torch.cuda.set_device(device)
        master_process = ddp_rank == 0
        # Each rank must see different data, or N GPUs would do 1 GPU's work
        seed_offset = ddp_rank
        # World size already multiplies the effective batch, so divide the
        # accumulation steps rather than silently training on N times more tokens
        assert gradient_accumulation_steps % ddp_world_size == 0, \
            f"gradient_accumulation_steps={gradient_accumulation_steps} " \
            f"must be divisible by world size {ddp_world_size}"
        gradient_accumulation_steps //= ddp_world_size
    else:
        ddp_local_rank, ddp_world_size, seed_offset = 0, 1, 0
        master_process = True

    assert lr_decay_iters is None or isinstance(lr_decay_iters, int), \
        f"lr_decay_iters must be None or an int, got {lr_decay_iters!r}"

    torch.manual_seed(seed + seed_offset)

    # Fall back rather than crash if the configured device is unavailable
    device = resolve_device(device)
    device_type = device_type_of(device)

    # Autocast only where it is real. MPS support is unreliable, so requesting a
    # low-precision dtype there is refused loudly instead of silently ignored.
    if dtype != 'float32':
        assert device_type == 'cuda', f"dtype={dtype} requires CUDA, got device={device}"
        ctx = torch.amp.autocast(device_type='cuda', dtype=getattr(torch, dtype))
    else:
        ctx = nullcontext()
    # float16 needs loss scaling to keep small gradients from flushing to zero;
    # bfloat16 has float32's exponent range and needs none.
    scaler = torch.amp.GradScaler(enabled=(dtype == 'float16'))

    if master_process:
        os.makedirs(out_dir, exist_ok=True)

    # Reopened every iteration below, unlike the barebones train.py: bounds
    # resident pages on a 17GB OpenWebText file read for 600k iterations, a
    # concern that doesn't exist at Shakespeare's ~1MB scale.
    #
    # optimizations/data/<dataset> first: that's where prepare.py writes
    # scale-only corpora (openwebtext) relative to its own location, not the
    # repo root. Datasets that never moved (shakespeare) fall back to the
    # shared repo-root data/<dataset>.
    scale_data_dir = os.path.join(_OPTIMIZATIONS_ROOT, 'data', dataset)
    data_dir = scale_data_dir if os.path.isdir(scale_data_dir) \
        else os.path.join(_REPO_ROOT, 'data', dataset)

    def open_split(split):
        return np.memmap(os.path.join(data_dir, f'{split}.bin'), dtype=np.uint16, mode='r')

    vocab_size = read_vocab_size(dataset)
    print(f"vocab_size = {vocab_size}")

    model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd,
                      block_size=block_size, bias=bias, vocab_size=vocab_size,
                      dropout=dropout)
    model = GPT(GPTConfig(**model_args)).to(device)
    make_fast(model)  # the one optimization to the architecture itself
    if master_process:
        print(f"device {device} | dtype {dtype} | world size {ddp_world_size} | "
              f"{model.get_num_params():,} parameters")

    # Capture the bare module BEFORE any wrapping. torch.compile prefixes
    # state_dict keys with "_orig_mod." and DDP prefixes them with "module.";
    # either would make the checkpoint unloadable by sample.py, so raw_model must
    # be taken here rather than after the wraps below.
    raw_model = model

    if compile_model:
        model = torch.compile(model)

    # Decay 2D weights (matmuls, embeddings) but not 1D ones (LayerNorm gains,
    # biases). Built from raw_model so the param groups are unaffected by
    # wrapper naming; wrapping does not clone parameters.
    decay = [p for p in raw_model.parameters() if p.dim() >= 2]
    no_decay = [p for p in raw_model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ], lr=learning_rate, betas=(beta1, beta2))

    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[ddp_local_rank] if device_type == 'cuda' else None)

    tokens_per_iter = gradient_accumulation_steps * batch_size * block_size * ddp_world_size
    if master_process:
        print(f"tokens per iteration: {tokens_per_iter:,}")

    log_file = log = None
    if master_process:
        log_file = open(os.path.join(out_dir, 'log.csv'), 'w', newline='')
        log = csv.writer(log_file)
        log.writerow(['iter', 'train_loss', 'val_loss', 'lr', 'tokens_per_sec', 'mfu'])

    best_val_loss = float('inf')
    saved_val_loss = float('nan')
    t_start = time.time()
    tokens_per_sec = mfu = 0.0

    for iter_num in range(max_iters + 1):
        lr = get_lr(iter_num)
        for group in optimizer.param_groups:
            group['lr'] = lr

        train_data = open_split('train')

        # Evaluate, log, and checkpoint on the best validation loss. Rank 0 only:
        # every rank holds identical weights, so N ranks evaluating is N-1 wasted.
        if (iter_num % eval_interval == 0 or iter_num == max_iters) and master_process:
            # model, not raw_model: compiled (and DDP-wrapped) forward passes
            # are safe here since estimate_loss runs under no_grad -- DDP's
            # all-reduce hooks fire on backward, never on a bare forward -- and
            # using the wrapped model keeps eval on the fast, compiled graph
            # instead of falling back to eager mode for every evaluation.
            losses = estimate_loss(model, train_data, open_split('val'),
                                   eval_iters, batch_size, block_size, device, ctx)
            print(f"iter {iter_num:5d} | train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | lr {lr:.2e} | "
                  f"{tokens_per_sec:,.0f} tok/s | mfu {mfu * 100:.2f}% | "
                  f"{time.time() - t_start:.0f}s")
            log.writerow([iter_num, f"{losses['train']:.4f}", f"{losses['val']:.4f}",
                          f"{lr:.6e}", f"{tokens_per_sec:.0f}", f"{mfu:.4f}"])
            log_file.flush()
            improved = losses['val'] < best_val_loss
            if improved:
                best_val_loss = losses['val']
            if (improved or always_save_checkpoint) and iter_num > 0:
                # raw_model, not model: torch.compile and DDP both prefix
                # state_dict keys ("_orig_mod." / "module.") and neither would
                # load in sample.py.
                torch.save({
                    'model': raw_model.state_dict(),
                    'model_args': model_args,
                    'optimizer': optimizer.state_dict(),
                    'iter_num': iter_num,
                    'val_loss': losses['val'],
                    'best_val_loss': best_val_loss,
                    'config': {'dataset': dataset, 'learning_rate': learning_rate},
                }, os.path.join(out_dir, 'ckpt.pt'))
                saved_val_loss = losses['val']

        t_iter = time.time()

        # Forward/backward, accumulating micro-batches before stepping
        for micro_step in range(gradient_accumulation_steps):
            if ddp:
                # All-reduce gradients only on the last micro-step. Syncing every
                # micro-step would waste (accum_steps - 1) full gradient exchanges.
                model.require_backward_grad_sync = \
                    micro_step == gradient_accumulation_steps - 1
            x, y = get_batch(train_data, batch_size, block_size, device)
            with ctx:
                _, loss = model(x, y)
                loss = loss / gradient_accumulation_steps
            scaler.scale(loss).backward()

        if grad_clip != 0.0:
            scaler.unscale_(optimizer)  # clip real gradients, not scaled ones
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        # Throughput, measured rather than asserted. Skip iter 0: it carries
        # one-time allocation and kernel autotuning costs.
        dt = time.time() - t_iter
        if iter_num > 0 and dt > 0:
            tokens_per_sec = tokens_per_iter / dt
            if promised_flops > 0:
                mfu = estimate_mfu(raw_model, tokens_per_iter, dt, promised_flops)

        if iter_num % log_interval == 0 and master_process:
            print(f"  iter {iter_num:5d} | "
                  f"loss {loss.item() * gradient_accumulation_steps:.4f} | "
                  f"{dt * 1000:.0f}ms | {tokens_per_sec:,.0f} tok/s")

    if master_process:
        log_file.close()
        print(f"\nbest val loss {best_val_loss:.4f} in {time.time() - t_start:.0f}s")
        print(f"{out_dir}/ckpt.pt holds the iteration scoring "
              f"val loss {saved_val_loss:.4f}")
    if ddp:
        from torch.distributed import destroy_process_group
        destroy_process_group()


if __name__ == "__main__":
    apply_overrides(globals())
    train()
