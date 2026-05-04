# GPT-2 124M on OpenWebText -- multi-GPU CUDA.
#
#   torchrun --standalone --nproc_per_node=8 -m optimizations.train \
#       optimizations/config/train_gpt2_124m.py
#
# This is the same model.py as the Shakespeare run. Nothing about the
# architecture changes here: only depth/width, the tokenizer (BPE rather than
# character-level), and the systems layer (DDP + bf16 + fused attention).
#
# Requires CUDA. bf16 and fused attention are unavailable on MPS, so this config
# will refuse to run there rather than silently fall back to fp32 and report a
# throughput number that means something different than it claims.

out_dir = 'out-gpt2-124m'
eval_interval = 250
eval_iters = 100
log_interval = 10
always_save_checkpoint = True  # spot instances get preempted; keep the latest

dataset = 'openwebtext'

# 12 layers / 12 heads / 768 dims == GPT-2 small, 124M parameters
n_layer = 12
n_head = 12
n_embd = 768
block_size = 1024
dropout = 0.0  # no dropout when pretraining on a corpus this large
bias = False
# optimizations/train.py always applies the fused-attention swap -- at
# block_size=1024 the manual path would materialize a 1024x1024 score matrix
# per head per layer, and the fused kernel never does. There is no flag for
# this here because the scale training loop IS the fast path, unconditionally.

# Tokens per step = (gradient_accumulation_steps / world_size) * batch_size
#                   * block_size * world_size, so world_size cancels:
#   64 * 12 * 1024 = 786,432 (~0.8M) tokens per optimizer step,
# in the range GPT-2 was trained at. Raise gradient_accumulation_steps (not
# batch_size) if a GPU runs out of memory: it trades wall-clock for memory
# without changing the effective batch.
batch_size = 12
gradient_accumulation_steps = 8 * 8  # divided by world size at runtime

max_iters = 600000
learning_rate = 6e-4
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95  # 0.95 rather than 0.99: standard for large-batch pretraining
grad_clip = 1.0

warmup_iters = 2000
lr_decay_iters = None  # None == decay over max_iters, so --max_iters still anneals
min_lr = 6e-5

device = 'cuda'
dtype = 'bfloat16'  # bf16 has fp32's exponent range, so no loss scaler needed
compile_model = True

# A100 80GB SXM bf16 dense peak. CHANGE THIS to match the actual rented GPU --
# 4090 = 165e12, H100 SXM = 989e12. An MFU figure against the wrong denominator
# is worse than no MFU figure.
promised_flops = 312e12
