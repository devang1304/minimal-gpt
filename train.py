"""
Training Script
===============

Train your GPT model on the Shakespeare dataset. Single process, float32, manual
attention -- no flag in this file changes what gets computed, only how much data
and for how long.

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

Distributed training, mixed precision, torch.compile, and fused attention all
wrap this same loop without changing it -- see optimizations/train.py.
"""

import csv
import math
import os
import time

import numpy as np
import torch

from configurator import apply_overrides, read_vocab_size, resolve_data_dir, resolve_device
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

# Training
max_iters = 5000
learning_rate = 1e-3
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0

# Learning rate decay
warmup_iters = 100
# None means "decay over exactly max_iters", so lowering --max_iters still ends
# the run at min_lr. A fixed number here that outlives max_iters would leave a
# short run training at near-peak LR the whole way and converging worse.
lr_decay_iters = None
min_lr = 1e-4

# System
device = 'mps'  # 'cpu', 'cuda', or 'mps' (for Apple Silicon)
seed = 1337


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
    horizon = lr_decay_iters if lr_decay_iters is not None else max_iters
    if iter_num < warmup_iters:
        return learning_rate * (iter_num + 1) / warmup_iters
    # >= rather than >, and the horizon <= warmup guard, because the decay window
    # is now user-controlled: --max_iters=100 with the default warmup_iters=100
    # leaves no window at all, and (it - warmup) / (horizon - warmup) would divide
    # by zero on the final iteration, killing the run before its last checkpoint.
    if iter_num >= horizon or horizon <= warmup_iters:
        return min_lr
    decay_ratio = (iter_num - warmup_iters) / (horizon - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


# ============================================================================
# LOSS ESTIMATION
# ============================================================================

@torch.no_grad()
def estimate_loss(model: GPT, train_data: np.ndarray, val_data: np.ndarray,
                  eval_iters: int, batch_size: int, block_size: int,
                  device: str) -> dict:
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

    Returns:
        Dictionary with 'train' and 'val' losses
    """
    model.eval()
    out = {}
    for split, data in (('train', train_data), ('val', val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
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
    global device

    # lr_decay_iters defaults to None, which opts it out of configurator's
    # value-vs-default type check, so validate it here rather than let a typo
    # surface as a TypeError deep in get_lr once warmup ends.
    assert lr_decay_iters is None or isinstance(lr_decay_iters, int), \
        f"lr_decay_iters must be None or an int, got {lr_decay_iters!r}"

    torch.manual_seed(seed)

    # Fall back rather than crash if the configured device is unavailable
    device = resolve_device(device)

    os.makedirs(out_dir, exist_ok=True)

    # Load data. memmap keeps the corpus on disk rather than in RAM -- at
    # Shakespeare's ~1MB scale that barely matters, so it is opened once here.
    data_dir = resolve_data_dir(dataset)
    train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')

    # Vocab size comes from the data, not from a hardcoded constant
    vocab_size = read_vocab_size(dataset)
    print(f"vocab_size = {vocab_size}")

    model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd,
                      block_size=block_size, bias=bias, vocab_size=vocab_size,
                      dropout=dropout)
    model = GPT(GPTConfig(**model_args)).to(device)
    print(f"device {device} | {model.get_num_params():,} parameters")

    # Decay 2D weights (matmuls, embeddings) but not 1D ones (LayerNorm gains,
    # biases). Shrinking a normalization gain toward zero is not regularization.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ], lr=learning_rate, betas=(beta1, beta2))

    tokens_per_iter = gradient_accumulation_steps * batch_size * block_size
    print(f"tokens per iteration: {tokens_per_iter:,}")

    log_file = open(os.path.join(out_dir, 'log.csv'), 'w', newline='')
    log = csv.writer(log_file)
    log.writerow(['iter', 'train_loss', 'val_loss', 'lr', 'tokens_per_sec'])

    best_val_loss = float('inf')
    saved_val_loss = float('nan')   # val loss of the weights actually on disk
    t_start = time.time()
    tokens_per_sec = 0.0

    for iter_num in range(max_iters + 1):
        lr = get_lr(iter_num)
        for group in optimizer.param_groups:
            group['lr'] = lr

        # Evaluate, log, and checkpoint on the best validation loss.
        if iter_num % eval_interval == 0 or iter_num == max_iters:
            losses = estimate_loss(model, train_data, val_data, eval_iters,
                                   batch_size, block_size, device)
            print(f"iter {iter_num:5d} | train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | lr {lr:.2e} | "
                  f"{tokens_per_sec:,.0f} tok/s | {time.time() - t_start:.0f}s")
            log.writerow([iter_num, f"{losses['train']:.4f}", f"{losses['val']:.4f}",
                          f"{lr:.6e}", f"{tokens_per_sec:.0f}"])
            log_file.flush()
            improved = losses['val'] < best_val_loss
            if improved:
                best_val_loss = losses['val']
            if (improved or always_save_checkpoint) and iter_num > 0:
                # val_loss is this checkpoint's own loss; best_val_loss is the
                # best seen so far. Under always_save_checkpoint the two differ,
                # and reporting only the latter would label these weights with a
                # loss they do not achieve.
                torch.save({
                    'model': model.state_dict(),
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
            x, y = get_batch(train_data, batch_size, block_size, device)
            _, loss = model(x, y)
            # Scale so the accumulated gradient is a mean, not a sum
            loss = loss / gradient_accumulation_steps
            loss.backward()

        if grad_clip != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # Throughput, measured rather than asserted. Skip iter 0: it carries
        # one-time allocation costs.
        dt = time.time() - t_iter
        if iter_num > 0 and dt > 0:
            tokens_per_sec = tokens_per_iter / dt

        if iter_num % log_interval == 0:
            print(f"  iter {iter_num:5d} | "
                  f"loss {loss.item() * gradient_accumulation_steps:.4f} | "
                  f"{dt * 1000:.0f}ms | {tokens_per_sec:,.0f} tok/s")

    log_file.close()
    print(f"\nbest val loss {best_val_loss:.4f} in {time.time() - t_start:.0f}s")
    print(f"{out_dir}/ckpt.pt holds the iteration scoring "
          f"val loss {saved_val_loss:.4f}")


if __name__ == "__main__":
    apply_overrides(globals())
    train()
