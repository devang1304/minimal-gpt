"""
Training Script
===============

Train your GPT model on the Shakespeare dataset.

    python train.py config/train_shakespeare.py
    python train.py config/train_shakespeare.py --max_iters=100 --device=cpu

What this script does:
1. Load data (memory-mapped, so the corpus never has to fit in RAM)
2. Create model
3. Training loop with forward/backward/clip/step, logging and checkpointing

Key concepts:
- Learning rate scheduling (warmup + cosine decay)
- Gradient accumulation (simulate larger batches than memory allows)
- Gradient clipping (one freak batch must not blow up the run)
- Checkpointing (keep the best model by validation loss, not the last one)

Mixed precision is deliberately absent on MPS: torch.autocast is unreliable there
and pretending otherwise would produce a speedup claim that does not survive
inspection. It is enabled for CUDA via --dtype=bfloat16.
"""

import csv
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch

from configurator import apply_overrides
from model import GPT, GPTConfig

# ============================================================================
# CONFIGURATION (will be overridden by config file)
# ============================================================================

# I/O
out_dir = 'out'
eval_interval = 250
log_interval = 10
eval_iters = 200
always_save_checkpoint = False

# Data
dataset = 'shakespeare'
batch_size = 64
block_size = 256
gradient_accumulation_steps = 1  # >1 simulates a larger batch than memory allows

# Model
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2
bias = False
use_flash = False  # fused attention; CUDA only, see model.CausalSelfAttention

# Training
max_iters = 5000
learning_rate = 1e-3
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0

# Learning rate decay
warmup_iters = 100
lr_decay_iters = 5000
min_lr = 1e-4

# System
device = 'mps'  # 'cpu', 'cuda', or 'mps' (for Apple Silicon)
dtype = 'float32'  # 'float32' | 'bfloat16' | 'float16' (bfloat16/float16: CUDA only)
compile_model = False  # torch.compile doesn't work well on MPS yet
seed = 1337
# Accelerator peak FLOPs/s, for the MFU column. 0 disables it rather than
# reporting a number against a made-up denominator. A100 bf16 = 312e12.
promised_flops = 0.0


# ============================================================================
# DATA LOADING
# ============================================================================

def get_batch(data: np.ndarray, batch_size: int, block_size: int, device: str):
    """
    Get a random batch of data.

    Every position in each window is a training example -- one forward pass
    yields block_size predictions, not one. That is what the causal mask buys.

    Args:
        data: Memory-mapped numpy array of token IDs
        batch_size: Number of sequences in batch
        block_size: Length of each sequence
        device: Device to put tensors on

    Returns:
        x: Input sequences (B, T)
        y: Target sequences (B, T) - shifted by 1
    """
    ix = torch.randint(len(data) - block_size, (batch_size,))
    # .astype(np.int64) is not optional: the .bin files are uint16 to halve their
    # size, and nn.Embedding rejects a uint16 index tensor.
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


# ============================================================================
# LEARNING RATE SCHEDULE
# ============================================================================

def get_lr(iter_num: int) -> float:
    """
    Learning rate schedule: linear warmup then cosine decay.

    Warmup exists because Adam's variance estimates are meaningless for the first
    few steps, so a full-size step early can wreck the initialization. Cosine
    decay takes large steps while far from a minimum and small ones while
    settling into it.

    Args:
        iter_num: Current iteration number

    Returns:
        Learning rate for this iteration
    """
    if iter_num < warmup_iters:
        return learning_rate * (iter_num + 1) / warmup_iters
    if iter_num > lr_decay_iters:
        return min_lr
    decay_ratio = (iter_num - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


# ============================================================================
# LOSS ESTIMATION
# ============================================================================

@torch.no_grad()
def estimate_loss(model: GPT, train_data: np.ndarray, val_data: np.ndarray,
                  eval_iters: int, batch_size: int, block_size: int,
                  device: str, ctx) -> dict:
    """
    Estimate loss over eval_iters batches.

    A single batch's loss is far too noisy to make decisions on -- averaging many
    is the difference between a real improvement and sampling luck. eval() also
    disables dropout, so this measures the model as it will actually be used.

    Args:
        model: The GPT model
        train_data, val_data: Numpy arrays of token IDs
        eval_iters: Number of batches to average over
        batch_size, block_size: Batch parameters
        device: Device string
        ctx: Autocast context

    Returns:
        Dictionary with 'train' and 'val' losses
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


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def train():
    """Main training loop."""
    global device, gradient_accumulation_steps

    # ---- Distributed setup -------------------------------------------------
    # torchrun sets RANK/LOCAL_RANK/WORLD_SIZE; its absence means single process.
    # Launch with: torchrun --nproc_per_node=8 train.py config/train_gpt2_124m.py
    ddp = int(os.environ.get('RANK', -1)) != -1
    if ddp:
        from torch.distributed import init_process_group
        from torch.nn.parallel import DistributedDataParallel as DDP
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

    torch.manual_seed(seed + seed_offset)
    if master_process:
        os.makedirs(out_dir, exist_ok=True)

    # Fall back rather than crash if the configured device is unavailable
    if device == 'mps' and not torch.backends.mps.is_available():
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    elif device.startswith('cuda') and not torch.cuda.is_available():
        device = 'cpu'
    device_type = 'cuda' if device.startswith('cuda') else device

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

    # Load data. memmap keeps the corpus on disk -- irrelevant for 1MB of
    # Shakespeare, essential for OpenWebText.
    data_dir = os.path.join('data', dataset)
    train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')

    # Vocab size comes from the data, not from a hardcoded constant
    meta_path = os.path.join(data_dir, 'meta.pkl')
    if os.path.exists(meta_path):
        import pickle
        with open(meta_path, 'rb') as f:
            vocab_size = pickle.load(f)['vocab_size']
    else:
        vocab_size = 50304  # GPT-2 BPE (50257) padded to a multiple of 64
    print(f"vocab_size = {vocab_size}")

    model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd,
                      block_size=block_size, bias=bias, vocab_size=vocab_size,
                      dropout=dropout, use_flash=use_flash)
    model = GPT(GPTConfig(**model_args)).to(device)
    if master_process:
        print(f"device {device} | dtype {dtype} | flash {use_flash} | "
              f"world size {ddp_world_size} | {model.get_num_params():,} parameters")

    if compile_model:
        model = torch.compile(model)

    # Decay 2D weights (matmuls, embeddings) but not 1D ones (LayerNorm gains,
    # biases). Shrinking a normalization gain toward zero is not regularization.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ], lr=learning_rate, betas=(beta1, beta2))

    # Wrap after building the optimizer so it holds the real parameters, and keep
    # a handle on the unwrapped model for checkpointing and MFU.
    raw_model = model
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
    t_start = t_last = time.time()
    tokens_per_sec = mfu = 0.0

    for iter_num in range(max_iters + 1):
        lr = get_lr(iter_num)
        for group in optimizer.param_groups:
            group['lr'] = lr

        # Evaluate, log, and checkpoint on the best validation loss. Rank 0 only:
        # every rank holds identical weights, so N ranks evaluating is N-1 wasted.
        if (iter_num % eval_interval == 0 or iter_num == max_iters) and master_process:
            losses = estimate_loss(raw_model, train_data, val_data, eval_iters,
                                   batch_size, block_size, device, ctx)
            print(f"iter {iter_num:5d} | train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | lr {lr:.2e} | "
                  f"{tokens_per_sec:,.0f} tok/s | mfu {mfu * 100:.2f}% | "
                  f"{time.time() - t_start:.0f}s")
            log.writerow([iter_num, f"{losses['train']:.4f}", f"{losses['val']:.4f}",
                          f"{lr:.6e}", f"{tokens_per_sec:.0f}", f"{mfu:.4f}"])
            log_file.flush()
            if losses['val'] < best_val_loss or always_save_checkpoint:
                best_val_loss = min(losses['val'], best_val_loss)
                if iter_num > 0:
                    # raw_model, not model: a DDP-wrapped state_dict prefixes every
                    # key with "module." and would not load in sample.py.
                    # Keys must match what sample.py expects: model_args + model
                    torch.save({
                        'model': raw_model.state_dict(),
                        'model_args': model_args,
                        'optimizer': optimizer.state_dict(),
                        'iter_num': iter_num,
                        'best_val_loss': best_val_loss,
                        'config': {'dataset': dataset, 'learning_rate': learning_rate},
                    }, os.path.join(out_dir, 'ckpt.pt'))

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
                # Scale so the accumulated gradient is a mean, not a sum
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
                mfu = raw_model.estimate_mfu(tokens_per_iter, dt, promised_flops)

        if iter_num % log_interval == 0 and master_process:
            print(f"  iter {iter_num:5d} | "
                  f"loss {loss.item() * gradient_accumulation_steps:.4f} | "
                  f"{dt * 1000:.0f}ms | {tokens_per_sec:,.0f} tok/s")
            t_last = time.time()

    if master_process:
        log_file.close()
        print(f"\nbest val loss {best_val_loss:.4f} in {time.time() - t_start:.0f}s "
              f"-> {out_dir}/ckpt.pt")
    if ddp:
        from torch.distributed import destroy_process_group
        destroy_process_group()


if __name__ == "__main__":
    apply_overrides(globals())
    train()
