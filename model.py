"""
Minimal GPT Model
=================

A GPT is one function: (token ids) -> (distribution over the next token), fit by
minimizing cross-entropy of next-token prediction. Each class below earns its place
by making that function learnable:

1. LayerNorm            - keeps activations in range so deep stacks train
2. CausalSelfAttention  - the ONLY place tokens exchange information
3. MLP                  - per-token computation on what attention gathered
4. Block                - one (gather, think) round, wired residually
5. GPT                  - embeddings + N blocks + projection back to vocabulary

The attention path is written out by hand (matmul -> scale -> mask -> softmax ->
matmul). F.scaled_dot_product_attention would be one faster line, but it hides the
mechanism this file exists to show. The fused path is opt-in via `use_flash`.

See gpt.py for the same model as a single self-contained file.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class GPTConfig:
    """
    GPT model configuration.

    Start small for debugging, then scale up:
    - Tiny:  n_layer=2, n_head=2, n_embd=64   (~400K params)
    - Small: n_layer=6, n_head=6, n_embd=384  (~10M params)
    - GPT-2: n_layer=12, n_head=12, n_embd=768 (~124M params)
    """
    block_size: int = 256      # Maximum sequence length (context window)
    vocab_size: int = 65       # Character-level vocab (update after building tokenizer)
    n_layer: int = 6           # Number of transformer blocks
    n_head: int = 6            # Number of attention heads
    n_embd: int = 384          # Embedding dimension
    dropout: float = 0.2       # Dropout probability
    bias: bool = False         # Use bias in Linear layers? (False is slightly better)
    use_flash: bool = False    # Opt into fused F.scaled_dot_product_attention (CUDA)


# ============================================================================
# LAYER NORM
# ============================================================================

class LayerNorm(nn.Module):
    """
    LayerNorm with optional bias.

    PyTorch's built-in LayerNorm doesn't support bias=False directly.
    This is a simple reimplementation.

    What is LayerNorm?
    - Normalizes activations across the feature dimension
    - Helps with training stability
    - Applied before attention and MLP in each block (pre-norm)
    """

    def __init__(self, ndim: int, bias: bool = True):
        """
        Args:
            ndim: Dimension to normalize over (embedding dimension)
            bias: Whether to include learnable bias
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply layer normalization.

        Args:
            x: Input tensor of shape (B, T, C)

        Returns:
            Normalized tensor of same shape
        """
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, eps=1e-5)


# ============================================================================
# SELF-ATTENTION
# ============================================================================

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal (masked) self-attention.

    This is THE core component of transformers. Every other operation in the
    network is per-token; this is the only place information crosses positions.

    Each token emits three vectors:
      query - what I am looking for
      key   - what I offer
      value - what I pass on if selected

    Token i scores every token j by q_i . k_j, softmaxes those scores into
    weights, and takes the weighted sum of values. The causal mask forces
    j <= i, so position i can never see its own future -- which is why all T
    positions can be trained simultaneously in a single forward pass.

    Multi-head: run this n_head times in parallel subspaces so different heads
    can learn different relations, then concatenate.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head  # Dimension per head
        self.dropout = config.dropout

        # One matmul produces Q, K and V together, then splits - cheaper than three
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Fused kernel is opt-in and CUDA-only; the manual path stays the default
        # so the mechanism above remains visible. MPS keeps the manual path.
        self.flash = config.use_flash and hasattr(F, 'scaled_dot_product_attention')

        # mask[i, j] == 1 iff token i may attend to token j. A buffer, not a
        # parameter: this is fixed geometry, never learned.
        self.register_buffer('mask', torch.tril(torch.ones(config.block_size, config.block_size))
                             .view(1, 1, config.block_size, config.block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply causal self-attention.

        Args:
            x: Input tensor of shape (B, T, C) where
               B = batch size
               T = sequence length
               C = embedding dimension (n_embd)

        Returns:
            Output tensor of shape (B, T, C)
        """
        B, T, C = x.size()

        # Project to Q, K, V and split back apart
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # (B, T, C) -> (B, n_head, T, head_dim): heads become a batch dimension
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.flash:
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        else:
            # Scale by 1/sqrt(head_dim): without it dot products grow with
            # dimension and softmax saturates into a one-hot, killing gradients.
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            # -inf becomes exactly 0 after softmax: the future is unreachable
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
            att = self.attn_dropout(F.softmax(att, dim=-1))
            y = att @ v                                       # (B, n_head, T, head_dim)

        y = y.transpose(1, 2).contiguous().view(B, T, C)      # concatenate heads
        return self.resid_dropout(self.c_proj(y))


# ============================================================================
# MLP (Feed-Forward Network)
# ============================================================================

class MLP(nn.Module):
    """
    Feed-forward network applied after attention in each block.

    Attention gathers context; this is where the model computes on it. Operates
    on each position independently - no cross-token interaction happens here.

    Architecture:
    - Linear: n_embd -> 4*n_embd (expand)
    - GELU activation
    - Linear: 4*n_embd -> n_embd (project back)
    - Dropout

    Why 4x expansion? A design choice inherited from the original transformer
    paper: the hidden layer is wider to give the network more capacity.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply MLP.

        Args:
            x: Input of shape (B, T, C)
        Returns:
            Output of shape (B, T, C)
        """
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


# ============================================================================
# TRANSFORMER BLOCK
# ============================================================================

class Block(nn.Module):
    """
    Single transformer block: gather context, then compute on it.

    Architecture (Pre-Norm):
        x = x + Attention(LayerNorm(x))
        x = x + MLP(LayerNorm(x))

    Pre-normalization (normalize going in, add the raw input back) leaves an
    unobstructed additive path from input to output. Gradients reach layer 0
    without passing through any nonlinearity - that is what makes depth
    trainable at all.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply attention then MLP, each residually."""
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


# ============================================================================
# FULL GPT MODEL
# ============================================================================

class GPT(nn.Module):
    """
    Full GPT Language Model.

    Architecture:
    1. Token embeddings: vocab_size -> n_embd
    2. Position embeddings: block_size -> n_embd
    3. Dropout
    4. N transformer blocks
    5. Final LayerNorm
    6. Language model head: n_embd -> vocab_size

    Weight tying: the LM head is the inverse of the token embedding, so they
    share one matrix. Saves vocab_size * n_embd parameters and improves loss.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)   # token identity
        self.wpe = nn.Embedding(config.block_size, config.n_embd)   # token position
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying - wte and lm_head become the same Parameter object
        self.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

        # Each block adds twice into the residual stream, so its variance grows
        # with depth. Shrink residual projections by 1/sqrt(2*n_layer) to undo it.
        for name, p in self.named_parameters():
            if name.endswith('c_proj.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        """
        Initialize weights.

        - Linear layers: Normal(0, 0.02)
        - Embeddings: Normal(0, 0.02)
        - Biases: Zero
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """
        Forward pass.

        Args:
            idx: Token indices of shape (B, T)
            targets: Target token indices of shape (B, T) for computing loss

        Returns:
            logits: (B, T, vocab_size) when training, (B, 1, vocab_size) at inference
            loss: Cross-entropy loss if targets provided, else None
        """
        b, t = idx.size()
        assert t <= self.config.block_size, \
            f"sequence of length {t} exceeds block_size {self.config.block_size}"

        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))   # identity + position

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            # reshape, not view: targets may be a non-contiguous slice (e.g.
            # batch[:, :-1]), which view() rejects.
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1))
        else:
            # Inference: only the last position's prediction is ever used, so
            # don't pay for lm_head across the whole sequence.
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int = None) -> torch.Tensor:
        """
        Generate new tokens autoregressively: predict, append, feed back in.

        Args:
            idx: Starting token indices (B, T)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature (1=normal, <1=greedy, >1=random)
            top_k: Only sample from top k most likely tokens

        Returns:
            Extended sequence (B, T + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop to the last block_size tokens - the model cannot see further back
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx

    def get_num_params(self, non_embedding: bool = True) -> int:
        """
        Count parameters in the model.

        Args:
            non_embedding: If True, exclude position embeddings from count

        Returns:
            Number of parameters
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.wpe.weight.numel()
        return n_params

    def estimate_mfu(self, tokens_per_iter: int, dt: float, promised_flops: float) -> float:
        """
        Model FLOPs Utilisation: what fraction of the accelerator's peak we achieve.

        Forward+backward costs roughly 6 FLOPs per parameter per token, plus the
        attention score matmuls which scale with sequence length (PaLM appendix B).

        Args:
            tokens_per_iter: batch_size * block_size * grad_accum * world_size
            dt: Seconds per iteration
            promised_flops: Accelerator peak FLOPs/s (e.g. A100 bf16 = 312e12)

        Returns:
            MFU as a fraction (0.0 - 1.0)
        """
        cfg = self.config
        flops_per_token = 6 * self.get_num_params(non_embedding=False) + \
            12 * cfg.n_layer * cfg.n_head * (cfg.n_embd // cfg.n_head) * cfg.block_size
        return (flops_per_token * tokens_per_iter / dt) / promised_flops


# ============================================================================
# SIMPLE TEST
# ============================================================================

def test_model():
    """Quick test to verify shapes are correct."""
    config = GPTConfig(
        block_size=64,
        vocab_size=65,
        n_layer=2,
        n_head=2,
        n_embd=64,
    )
    model = GPT(config)
    print(f"Model has {model.get_num_params():,} parameters")

    # Test forward pass
    idx = torch.randint(0, config.vocab_size, (2, 32))  # (B=2, T=32)
    logits, loss = model(idx, targets=idx)
    print(f"Logits shape: {logits.shape}")  # Should be (2, 32, 65)
    print(f"Loss: {loss.item():.4f}")

    # Test generation
    model.eval()
    with torch.no_grad():
        generated = model.generate(idx[:, :5], max_new_tokens=10)
    print(f"Generated shape: {generated.shape}")  # Should be (2, 15)

    print("✅ Model test passed!")


if __name__ == "__main__":
    test_model()
