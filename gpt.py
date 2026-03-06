"""
gpt.py — a complete GPT in one file.
====================================

A GPT is ONE function:

    (sequence of token ids) -> (probability distribution over the next token)

fit by minimizing the cross-entropy of next-token prediction. Nothing else is
essential. Every component below exists only to make that one function learnable,
which is why each gets a handful of lines and not one more:

  1. text is not numbers .................. stoi/itos, a character bijection
  2. integers have no geometry ............ wte, a learned vector per token
  3. attention is permutation-invariant ... wpe, a learned vector per position
  4. tokens must communicate — ONLY HERE .. CausalSelfAttention
  5. each token needs private compute ..... MLP, 4x expansion
  6. one round is shallow ................. Block x N, residual stream + pre-LayerNorm
  7. vectors back to token space .......... lm_head, weight-tied to wte
  8. it must be fit ....................... cross-entropy + AdamW + warmup/cosine
  9. it must be used ...................... autoregressive sampling

Step 4 is the whole atom. Every other operation in this network is per-token;
attention is the only place where information crosses positions. The causal mask
is the reason all T positions train in a single pass instead of one at a time —
that, not the math, is why transformers displaced RNNs.

The attention path here is written out by hand (matmul -> scale -> mask -> softmax
-> matmul) rather than calling F.scaled_dot_product_attention. The fused kernel is
faster and one line, but it hides the exact thing this file exists to demonstrate.

Run:  python gpt.py            (trains, then samples)
Knobs: MAX_ITERS=200 python gpt.py
"""

import math
import os
import time
from dataclasses import dataclass

import requests
import torch
import torch.nn as nn
from torch.nn import functional as F

# ---------------------------------------------------------------- hyperparameters
# Kept identical to config/train_shakespeare.py so numbers are comparable.
BATCH_SIZE = 64
BLOCK_SIZE = 256          # context length: how far back the model can see
N_LAYER = 6
N_HEAD = 6
N_EMBD = 384              # 384 / 6 heads = 64 dims per head
DROPOUT = 0.2
BIAS = False              # biases in Linear/LayerNorm; off is marginally better

MAX_ITERS = int(os.environ.get('MAX_ITERS', 5000))
EVAL_INTERVAL = int(os.environ.get('EVAL_INTERVAL', 250))
EVAL_ITERS = 200
LEARNING_RATE = 1e-3
WARMUP_ITERS = 100
MIN_LR = 1e-4
WEIGHT_DECAY = 1e-1
GRAD_CLIP = 1.0
SEED = 1337

DATA_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
OUT_DIR = 'out-gpt'


# ----------------------------------------------------------------------- 1. data
def load_data(device):
    """Download Tiny Shakespeare, build a character vocab, split 90/10.

    Character-level keeps the tokenizer honest: a 65-entry bijection you can
    print in full. Vocab is sorted so the mapping is reproducible across runs.
    """
    os.makedirs('data/shakespeare', exist_ok=True)
    path = 'data/shakespeare/input.txt'
    if not os.path.exists(path):
        print('downloading tiny shakespeare...')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(requests.get(DATA_URL, timeout=30).text)
    text = open(path, encoding='utf-8').read()

    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    print(f'{len(text):,} chars, vocab {len(chars)}: {"".join(chars)!r}')
    return data[:n].to(device), data[n:].to(device), stoi, itos


def get_batch(data, batch_size, block_size):
    """Sample batch_size random windows. y is x shifted one position left.

    Every position in the window is a training example, which is what the causal
    mask buys: one forward pass yields block_size predictions, not one.
    """
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])
    return x, y


# ---------------------------------------------------------------------- 2. model
@dataclass
class GPTConfig:
    block_size: int = BLOCK_SIZE
    vocab_size: int = 65
    n_layer: int = N_LAYER
    n_head: int = N_HEAD
    n_embd: int = N_EMBD
    dropout: float = DROPOUT
    bias: bool = BIAS


class LayerNorm(nn.Module):
    """LayerNorm with optional bias. torch's built-in can't switch bias off.

    Normalizes each token's feature vector to zero mean / unit variance, then
    applies a learned scale and shift. Keeps activations in a sane range so deep
    stacks stay trainable.
    """

    def __init__(self, ndim, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention — the only place tokens exchange info.

    Each token emits three vectors: a query (what I'm looking for), a key (what I
    offer), and a value (what I pass on if selected). Token i scores every token j
    by q_i . k_j, softmaxes those scores into weights, and takes the weighted sum
    of values. The mask forces j <= i, so position i can never see its own future
    and every position is a valid training target simultaneously.

    Multi-head = do this n_head times in parallel subspaces, so one head can track
    syntax while another tracks long-range reference, then concatenate.
    """

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        # One matmul produces Q, K and V together, then splits — cheaper than three.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        # Lower-triangular ones: mask[i, j] == 1 iff token i may attend to token j.
        # A buffer, not a parameter — it is fixed geometry, never learned.
        # persistent=False keeps it out of state_dict: it is fully derivable
        # from block_size, so saving it would only bloat every checkpoint (and
        # model.py's GPT does the same, so the two stay checkpoint-compatible).
        self.register_buffer('mask', torch.tril(torch.ones(config.block_size, config.block_size))
                             .view(1, 1, config.block_size, config.block_size),
                             persistent=False)

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim): heads become a batch dimension.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # Scale by 1/sqrt(head_dim): without it, dot products grow with dimension
        # and softmax saturates into a one-hot, killing the gradient.
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))  # -inf -> 0 after softmax
        att = self.attn_dropout(F.softmax(att, dim=-1))
        y = att @ v                                              # (B, nh, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)         # concat heads
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Per-token feed-forward. Attention gathers; this is where the model thinks.

    Widen 4x, apply a nonlinearity, project back. Operates on each position
    independently — no cross-token interaction happens here.
    """

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """One transformer block: gather context, then think about it.

    Pre-norm (normalize going in, add the raw input back) leaves an unobstructed
    additive path from input to output. Gradients reach layer 0 without passing
    through any nonlinearity, which is what makes depth trainable at all.
    """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """The whole model: embed, N blocks, project back to vocabulary."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)     # token identity
        self.wpe = nn.Embedding(config.block_size, config.n_embd)     # token position
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying: lm_head is the inverse of wte, so share one matrix. Saves
        # vocab_size * n_embd parameters and measurably improves loss.
        self.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        # Each block adds twice into the residual stream, so its variance grows
        # with depth. Shrink residual projections by 1/sqrt(2 * n_layer) to undo it.
        for name, p in self.named_parameters():
            if name.endswith('c_proj.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        b, t = idx.size()
        assert t <= self.config.block_size, f"sequence of length {t} exceeds block_size {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))   # identity + position
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        if targets is not None:
            logits = self.lm_head(x)
            # reshape, not view: targets may be a non-contiguous slice
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1))
        else:
            # Inference: only the last position's prediction is ever used, so
            # don't pay for lm_head over the whole sequence.
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss

    def get_num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        return n - self.wpe.weight.numel() if non_embedding else n

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Sample autoregressively: predict, append, feed back in.

        temperature < 1 sharpens the distribution (safer, more repetitive);
        top_k truncates it to the k most likely tokens (cuts off the nonsense tail).
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]   # can't see further back
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx


# ------------------------------------------------------------------- 3. training
def get_lr(it):
    """Linear warmup, then cosine decay to MIN_LR.

    Warmup: Adam's variance estimates are garbage for the first few steps, so a
    full-size step early can wreck the init. Cosine decay: take big steps while
    far from a minimum, small ones while settling into it.
    """
    if it < WARMUP_ITERS:
        return LEARNING_RATE * (it + 1) / WARMUP_ITERS
    # Guards a zero-width decay window (MAX_ITERS <= WARMUP_ITERS), which
    # MAX_ITERS=100 with the default 100-step warmup would otherwise hit.
    if it >= MAX_ITERS or MAX_ITERS <= WARMUP_ITERS:
        return MIN_LR
    ratio = (it - WARMUP_ITERS) / (MAX_ITERS - WARMUP_ITERS)
    return MIN_LR + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (LEARNING_RATE - MIN_LR)


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    """Average loss over many batches. A single batch is far too noisy to act on."""
    model.eval()
    out = {}
    for split, data in (('train', train_data), ('val', val_data)):
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(data, BATCH_SIZE, BLOCK_SIZE)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    train_data, val_data, stoi, itos = load_data(device)

    config = GPTConfig(vocab_size=len(stoi))
    model = GPT(config).to(device)
    print(f'device {device} | {model.get_num_params():,} parameters')

    # Decay 2D weights (matmuls, embeddings) but not 1D ones (LayerNorm gains,
    # biases). Shrinking a normalization gain toward zero is not regularization.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([
        {'params': decay, 'weight_decay': WEIGHT_DECAY},
        {'params': no_decay, 'weight_decay': 0.0},
    ], lr=LEARNING_RATE, betas=(0.9, 0.99))

    log = open(os.path.join(OUT_DIR, 'log.csv'), 'w')
    log.write('iter,train_loss,val_loss,lr\n')
    best_val, t0 = float('inf'), time.time()

    for it in range(MAX_ITERS + 1):
        lr = get_lr(it)
        for group in optimizer.param_groups:
            group['lr'] = lr

        if it % EVAL_INTERVAL == 0 or it == MAX_ITERS:
            losses = estimate_loss(model, train_data, val_data)
            print(f"iter {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| lr {lr:.2e} | {time.time() - t0:.0f}s")
            log.write(f"{it},{losses['train']:.4f},{losses['val']:.4f},{lr:.6e}\n")
            log.flush()
            if losses['val'] < best_val:
                best_val = losses['val']
                torch.save({'model': model.state_dict(), 'model_args': vars(config),
                            'iter': it, 'val_loss': best_val, 'stoi': stoi, 'itos': itos},
                           os.path.join(OUT_DIR, 'ckpt.pt'))

        x, y = get_batch(train_data, BATCH_SIZE, BLOCK_SIZE)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Clip the global gradient norm: one freak batch shouldn't blow up the run.
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

    log.close()
    print(f'\nbest val loss {best_val:.4f} in {time.time() - t0:.0f}s -> {OUT_DIR}/ckpt.pt\n')

    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)   # start from "\n"
    out = model.generate(context, max_new_tokens=500, temperature=0.8, top_k=200)
    print(''.join(itos[i] for i in out[0].tolist()))


if __name__ == '__main__':
    main()
