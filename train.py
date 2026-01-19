"""
Training Script
===============

Train your GPT model on the Shakespeare dataset.

What this script does:
1. Load data
2. Create model
3. Training loop with:
   - Forward pass
   - Loss computation
   - Backward pass
   - Optimizer step
   - Logging
   - Checkpointing

Key concepts:
- Gradient accumulation (simulate larger batches)
- Learning rate scheduling (warmup + cosine decay)  
- Mixed precision training (optional, may not work on MPS)
- Checkpointing (save best model)

Reference: nanoGPT train.py (~300 lines)
"""

import os
import time
import math
from contextlib import nullcontext

import numpy as np
import torch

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
lr_decay_iters = 5000
min_lr = 1e-4

# System
device = 'mps'  # 'cpu', 'cuda', or 'mps' (for Apple Silicon)
compile_model = False  # torch.compile doesn't work well on MPS yet
seed = 1337


# ============================================================================
# DATA LOADING
# ============================================================================

def get_batch(data: np.ndarray, batch_size: int, block_size: int, device: str):
    """
    Get a random batch of data.
    
    Args:
        data: Memory-mapped numpy array of token IDs
        batch_size: Number of sequences in batch
        block_size: Length of each sequence
        device: Device to put tensors on
    
    Returns:
        x: Input sequences (B, T)
        y: Target sequences (B, T) - shifted by 1
    
    TODO:
    1. Generate random starting indices
    2. Stack sequences to create batch
    3. Targets are inputs shifted by 1 position
    
    Hint:
        ix = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i+block_size]) for i in ix])
        y = torch.stack([torch.from_numpy(data[i+1:i+1+block_size]) for i in ix])
    """
    # YOUR CODE HERE
    raise NotImplementedError("Implement get_batch")


# ============================================================================
# LEARNING RATE SCHEDULE
# ============================================================================

def get_lr(iter_num: int) -> float:
    """
    Learning rate schedule: linear warmup then cosine decay.
    
    Args:
        iter_num: Current iteration number
    
    Returns:
        Learning rate for this iteration
    
    TODO:
    1. If iter_num < warmup_iters: linear warmup from 0 to learning_rate
    2. If iter_num > lr_decay_iters: return min_lr
    3. Else: cosine decay from learning_rate to min_lr
    
    Cosine decay formula:
        decay_ratio = (iter_num - warmup_iters) / (lr_decay_iters - warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (learning_rate - min_lr)
    """
    # YOUR CODE HERE
    raise NotImplementedError("Implement get_lr")


# ============================================================================
# LOSS ESTIMATION
# ============================================================================

@torch.no_grad()
def estimate_loss(model: GPT, train_data: np.ndarray, val_data: np.ndarray, 
                  eval_iters: int, batch_size: int, block_size: int, 
                  device: str, ctx) -> dict:
    """
    Estimate loss over eval_iters batches.
    
    Args:
        model: The GPT model
        train_data, val_data: Numpy arrays of token IDs
        eval_iters: Number of batches to average over
        batch_size, block_size: Batch parameters
        device: Device string
        ctx: Autocast context
    
    Returns:
        Dictionary with 'train' and 'val' losses
    
    TODO:
    1. Set model to eval mode
    2. For each split (train/val):
       - Accumulate loss over eval_iters batches
       - Average the losses
    3. Set model back to train mode
    4. Return {'train': train_loss, 'val': val_loss}
    """
    # YOUR CODE HERE
    raise NotImplementedError("Implement estimate_loss")


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def train():
    """
    Main training loop.
    
    TODO (high level):
    1. Set random seeds
    2. Load data (train.bin and val.bin)
    3. Create model
    4. Create optimizer (AdamW with weight decay)
    5. Training loop:
       - Get batch
       - Forward pass
       - Backward pass  
       - Clip gradients
       - Optimizer step
       - Log progress
       - Periodically evaluate and save checkpoint
    """
    # Setup
    torch.manual_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    
    # TODO: Determine device
    # Hint: device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    # TODO: Load data
    # Hint: train_data = np.memmap('data/shakespeare/train.bin', dtype=np.uint16, mode='r')
    
    # TODO: Create model
    # config = GPTConfig(...)
    # model = GPT(config)
    # model.to(device)
    
    # TODO: Create optimizer
    # optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, ...)
    
    # TODO: Training loop
    # for iter_num in range(max_iters):
    #     1. Update learning rate
    #     2. Get batch
    #     3. Forward pass (with autocast context if using)
    #     4. Backward pass
    #     5. Gradient clipping
    #     6. Optimizer step
    #     7. Logging
    #     8. Periodic evaluation
    
    raise NotImplementedError("Implement train()")


if __name__ == "__main__":
    train()
