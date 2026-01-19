"""
Minimal GPT Model
=================

This is the heart of your implementation. Build the GPT model step by step.

Implementation Order:
1. LayerNorm (custom, with optional bias)
2. CausalSelfAttention (the key innovation of transformers)
3. MLP (feed-forward network)
4. Block (combines attention + MLP with residuals)
5. GPT (full model stacking blocks)

Reference: nanoGPT's model.py (~300 lines total)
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
    
    TODO:
    1. Create learnable weight parameter (size: ndim)
    2. Optionally create learnable bias parameter (size: ndim)
    3. In forward: normalize input, then scale by weight and shift by bias
    
    Reference: nanoGPT model.py lines 18-27
    """
    
    def __init__(self, ndim: int, bias: bool = True):
        """
        Args:
            ndim: Dimension to normalize over (embedding dimension)
            bias: Whether to include learnable bias
        """
        super().__init__()
        # TODO: Create self.weight as nn.Parameter of ones
        # TODO: Create self.bias as nn.Parameter of zeros (or None if bias=False)
        raise NotImplementedError("Implement LayerNorm.__init__")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply layer normalization.
        
        Args:
            x: Input tensor of shape (B, T, C)
            
        Returns:
            Normalized tensor of same shape
        
        TODO: Use F.layer_norm with your weight and bias
        Hint: F.layer_norm(x, self.weight.shape, self.weight, self.bias, eps=1e-5)
        """
        raise NotImplementedError("Implement LayerNorm.forward")


# ============================================================================
# SELF-ATTENTION
# ============================================================================

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal (masked) self-attention.
    
    This is THE core component of transformers. Take your time here.
    
    How attention works:
    1. Project input to Query (Q), Key (K), Value (V)
    2. Compute attention scores: Q @ K.T / sqrt(d_k)
    3. Apply causal mask (can only attend to past tokens)
    4. Softmax to get attention weights
    5. Weighted sum of Values
    6. Project output
    
    Multi-head: Split computation into multiple "heads" that can
    learn different attention patterns. Concatenate results.
    
    TODO:
    1. __init__: Create projection layers and causal mask
    2. forward: Implement attention computation
    
    Reference: nanoGPT model.py lines 29-76
    """
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head  # Dimension per head
        self.dropout = config.dropout
        
        # TODO: Create these layers:
        # 1. self.c_attn: Linear layer projecting to Q, K, V combined (n_embd -> 3*n_embd)
        # 2. self.c_proj: Output projection (n_embd -> n_embd)
        # 3. self.attn_dropout: Dropout for attention weights
        # 4. self.resid_dropout: Dropout for output
        
        # TODO: Register causal mask as buffer (lower triangular matrix)
        # Hint: torch.tril(torch.ones(block_size, block_size))
        
        raise NotImplementedError("Implement CausalSelfAttention.__init__")
    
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
        
        TODO (step by step):
        1. Get B, T, C from x.size()
        2. Project x to Q, K, V using self.c_attn, then split
        3. Reshape for multi-head: (B, T, C) -> (B, n_head, T, head_dim)
           Hint: k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        4. Compute attention: att = (Q @ K.T) / sqrt(head_dim)
        5. Apply causal mask: att = att.masked_fill(mask == 0, float('-inf'))
        6. Apply softmax: att = F.softmax(att, dim=-1)
        7. Apply dropout to attention weights
        8. Compute output: y = att @ V
        9. Reshape back: (B, n_head, T, head_dim) -> (B, T, C)
        10. Apply output projection and residual dropout
        
        Alternative: Use F.scaled_dot_product_attention for Flash Attention
        """
        raise NotImplementedError("Implement CausalSelfAttention.forward")


# ============================================================================
# MLP (Feed-Forward Network)
# ============================================================================

class MLP(nn.Module):
    """
    Feed-forward network applied after attention in each block.
    
    Architecture:
    - Linear: n_embd -> 4*n_embd (expand)
    - GELU activation
    - Linear: 4*n_embd -> n_embd (project back)
    - Dropout
    
    Why 4x expansion? This is a design choice from the original transformer
    paper. The hidden layer is larger to give the network more capacity.
    
    Reference: nanoGPT model.py lines 78-92
    """
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        # TODO: Create layers:
        # 1. self.c_fc: Linear(n_embd, 4*n_embd)
        # 2. self.gelu: nn.GELU()
        # 3. self.c_proj: Linear(4*n_embd, n_embd)
        # 4. self.dropout: nn.Dropout(dropout)
        raise NotImplementedError("Implement MLP.__init__")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply MLP.
        
        Args:
            x: Input of shape (B, T, C)
        Returns:
            Output of shape (B, T, C)
        
        TODO: x -> c_fc -> gelu -> c_proj -> dropout
        """
        raise NotImplementedError("Implement MLP.forward")


# ============================================================================
# TRANSFORMER BLOCK
# ============================================================================

class Block(nn.Module):
    """
    Single transformer block.
    
    Architecture (Pre-Norm):
        x = x + Attention(LayerNorm(x))
        x = x + MLP(LayerNorm(x))
    
    Key concepts:
    - Pre-normalization: Apply LayerNorm BEFORE attention/MLP (more stable)
    - Residual connections: Add input to output (helps gradient flow)
    
    Reference: nanoGPT model.py lines 94-106
    """
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        # TODO: Create:
        # 1. self.ln_1: LayerNorm for before attention
        # 2. self.attn: CausalSelfAttention
        # 3. self.ln_2: LayerNorm for before MLP
        # 4. self.mlp: MLP
        raise NotImplementedError("Implement Block.__init__")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply transformer block.
        
        TODO:
        1. x = x + self.attn(self.ln_1(x))
        2. x = x + self.mlp(self.ln_2(x))
        3. return x
        """
        raise NotImplementedError("Implement Block.forward")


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
    
    Weight tying: Token embeddings are shared with LM head
    (reduces parameters and improves performance)
    
    Reference: nanoGPT model.py lines 118-330
    """
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        
        # TODO: Create:
        # 1. self.wte: Token embeddings (nn.Embedding)
        # 2. self.wpe: Position embeddings (nn.Embedding)
        # 3. self.drop: Dropout
        # 4. self.blocks: nn.ModuleList of Block layers
        # 5. self.ln_f: Final LayerNorm
        # 6. self.lm_head: Linear projection to vocab_size
        
        # TODO: Apply weight initialization
        # TODO: Share weights between wte and lm_head
        
        raise NotImplementedError("Implement GPT.__init__")
    
    def _init_weights(self, module: nn.Module) -> None:
        """
        Initialize weights.
        
        - Linear layers: Normal(0, 0.02)
        - Embeddings: Normal(0, 0.02)
        - Biases: Zero
        
        Special: Scale residual projections by 1/sqrt(2*n_layer)
        
        TODO: Implement proper initialization
        Hint: Use isinstance() to check module type
        """
        raise NotImplementedError("Implement GPT._init_weights")
    
    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """
        Forward pass.
        
        Args:
            idx: Token indices of shape (B, T)
            targets: Target token indices of shape (B, T) for computing loss
        
        Returns:
            logits: Predictions of shape (B, T, vocab_size)
            loss: Cross-entropy loss if targets provided, else None
        
        TODO:
        1. Get device and check sequence length <= block_size
        2. Create position indices: torch.arange(T)
        3. Get token embeddings: tok_emb = self.wte(idx)
        4. Get position embeddings: pos_emb = self.wpe(pos)
        5. Add and apply dropout: x = self.drop(tok_emb + pos_emb)
        6. Pass through all blocks
        7. Apply final layer norm
        8. If targets: compute logits for all positions, compute loss
        9. If no targets: only compute logits for last position (inference)
        """
        raise NotImplementedError("Implement GPT.forward")
    
    def generate(self, idx: torch.Tensor, max_new_tokens: int, 
                 temperature: float = 1.0, top_k: int = None) -> torch.Tensor:
        """
        Generate new tokens autoregressively.
        
        Args:
            idx: Starting token indices (B, T)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature (1=normal, <1=greedy, >1=random)
            top_k: Only sample from top k most likely tokens
        
        Returns:
            Extended sequence (B, T + max_new_tokens)
        
        TODO:
        1. Loop max_new_tokens times:
           a. Crop idx to last block_size tokens if needed
           b. Forward pass to get logits
           c. Take logits for last position only
           d. Divide by temperature
           e. If top_k: zero out logits below top_k threshold
           f. Apply softmax
           g. Sample from distribution
           h. Append new token to idx
        2. Return idx
        
        Hint: Use torch.multinomial for sampling
        """
        raise NotImplementedError("Implement GPT.generate")
    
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
