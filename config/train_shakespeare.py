# Configuration for training on Shakespeare with M2 Max
# Usage: python train.py config/train_shakespeare.py

# Output directory
out_dir = 'out-shakespeare'

# Evaluation settings
eval_interval = 250  # Evaluate every N iters
eval_iters = 200     # Batches to average for eval
log_interval = 10    # Print loss every N iters

# Data
dataset = 'shakespeare'

# Model architecture (small for fast iteration)
n_layer = 6
n_head = 6
n_embd = 384
block_size = 256
dropout = 0.2
bias = False

# Training
batch_size = 64  # M2 Max can handle this
max_iters = 5000
learning_rate = 1e-3
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0

# Learning rate schedule
warmup_iters = 100
lr_decay_iters = 5000
min_lr = 1e-4

# M2 Max specific settings
device = 'mps'       # Use Apple GPU
compile_model = False  # torch.compile doesn't fully support MPS yet

# Checkpointing
always_save_checkpoint = False  # Only save when val improves
