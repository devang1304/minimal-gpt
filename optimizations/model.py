"""
Optimizations: fused attention + hardware-efficiency measurement
==================================================================

model.py computes attention by hand (matmul -> scale -> mask -> softmax ->
matmul) with no flag and no fast path -- that absence is the point of it. This
file adds the one thing that changes speed, not architecture: swap the fused
kernel in AFTER a model is built, so the swap is provably weight-preserving
rather than a second implementation that could drift from the first.

    model = GPT(GPTConfig(...))     # barebones, model.py, manual attention
    make_fast(model)                # same object, same weights, fused attention

Nothing in model.py or train.py imports this file -- the swap is opt-in by
construction, not by a flag threaded through GPTConfig.
"""

import torch.nn.functional as F

from model import CausalSelfAttention, GPT


class FastCausalSelfAttention(CausalSelfAttention):
    """CausalSelfAttention with F.scaled_dot_product_attention in place of the
    manual matmul/mask/softmax/matmul. Adds no attributes and no parameters --
    only forward() differs -- which is what makes reclassing an existing
    instance (below) safe: the weights are untouched, only method lookup changes.

    Assumes the standard causal pattern: it passes is_causal=True and never
    reads self.mask, so it stays exactly equivalent to the manual path only as
    long as nothing ever customizes that buffer (e.g. for padding or a
    sliding window) -- nothing in this codebase does today.
    """

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


def make_fast(model: GPT) -> GPT:
    """Swap every block's attention to the fused kernel, in place.

    Re-classing rather than rebuilding: FastCausalSelfAttention adds no state,
    so the existing weights, optimizer references, and object identity are all
    preserved -- this is the SAME model, just faster.
    """
    for block in model.blocks:
        block.attn.__class__ = FastCausalSelfAttention
    return model


def estimate_mfu(model: GPT, tokens_per_iter: int, dt: float, promised_flops: float) -> float:
    """
    Model FLOPs Utilisation: what fraction of the accelerator's peak we achieve.

    A hardware-efficiency measurement, not an architectural property -- which is
    why it lives here rather than as a method on the barebones GPT class.

    Forward+backward costs roughly 6 FLOPs per parameter per token, plus the
    attention score matmuls which scale with sequence length (PaLM appendix B).

    Args:
        tokens_per_iter: batch_size * block_size * grad_accum * world_size
        dt: Seconds per iteration
        promised_flops: Accelerator peak FLOPs/s (e.g. A100 bf16 = 312e12)

    Returns:
        MFU as a fraction (0.0 - 1.0)
    """
    cfg = model.config
    flops_per_token = 6 * model.get_num_params(non_embedding=False) + \
        12 * cfg.n_layer * cfg.n_head * (cfg.n_embd // cfg.n_head) * cfg.block_size
    return (flops_per_token * tokens_per_iter / dt) / promised_flops
