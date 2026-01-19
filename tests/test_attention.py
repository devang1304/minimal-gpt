"""
Unit tests for attention mechanism.
Run: pytest tests/test_attention.py -v

These tests help verify your attention implementation step-by-step.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import torch
import torch.nn.functional as F
import math


class TestAttentionMath:
    """Test the core attention math (before implementing the class)."""
    
    def test_qkv_projection(self):
        """Test that Q, K, V projections have correct shapes."""
        B, T, C = 2, 8, 64  # batch, sequence, embedding
        n_head = 4
        head_dim = C // n_head
        
        x = torch.randn(B, T, C)
        
        # Single linear layer for all three
        c_attn = torch.nn.Linear(C, 3 * C, bias=False)
        
        # Project and split
        qkv = c_attn(x)  # (B, T, 3*C)
        q, k, v = qkv.split(C, dim=2)  # Each is (B, T, C)
        
        assert q.shape == (B, T, C)
        assert k.shape == (B, T, C)
        assert v.shape == (B, T, C)
    
    def test_multihead_reshape(self):
        """Test reshaping for multi-head attention."""
        B, T, C = 2, 8, 64
        n_head = 4
        head_dim = C // n_head
        
        q = torch.randn(B, T, C)
        
        # Reshape: (B, T, C) -> (B, n_head, T, head_dim)
        q_heads = q.view(B, T, n_head, head_dim).transpose(1, 2)
        
        assert q_heads.shape == (B, n_head, T, head_dim)
    
    def test_attention_scores(self):
        """Test attention score computation."""
        B, n_head, T, head_dim = 2, 4, 8, 16
        
        q = torch.randn(B, n_head, T, head_dim)
        k = torch.randn(B, n_head, T, head_dim)
        
        # Q @ K.T, scaled
        att = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
        
        assert att.shape == (B, n_head, T, T)
    
    def test_causal_mask(self):
        """Test causal masking."""
        T = 8
        
        # Create causal mask (lower triangular)
        mask = torch.tril(torch.ones(T, T))
        
        # Position (i, j) should be 1 if j <= i, else 0
        assert mask[0, 0] == 1  # Can attend to self
        assert mask[0, 1] == 0  # Can't attend to future
        assert mask[7, 0] == 1  # Can attend to past
        assert mask[7, 7] == 1  # Can attend to self
    
    def test_masked_softmax(self):
        """Test softmax with causal mask."""
        B, n_head, T, _ = 2, 4, 8, 8
        
        att = torch.randn(B, n_head, T, T)
        mask = torch.tril(torch.ones(T, T))
        
        # Apply mask: set masked positions to -inf
        att = att.masked_fill(mask == 0, float('-inf'))
        
        # Softmax - -inf positions become 0
        att = F.softmax(att, dim=-1)
        
        # Check: First row should only have weight on first column
        # (since all other positions are masked)
        assert att[0, 0, 0, 0] == 1.0  # All weight on position 0
        assert att[0, 0, 0, 1:].sum() < 1e-6  # No weight on future
        
        # Check: Last row should have weights distributed
        assert att[0, 0, -1, :].sum() == pytest.approx(1.0, abs=1e-5)
    
    def test_weighted_sum(self):
        """Test computing output as weighted sum of values."""
        B, n_head, T, head_dim = 2, 4, 8, 16
        
        att = torch.randn(B, n_head, T, T)
        att = F.softmax(att, dim=-1)  # Valid attention weights
        v = torch.randn(B, n_head, T, head_dim)
        
        # Output is weighted sum of values
        y = att @ v
        
        assert y.shape == (B, n_head, T, head_dim)
    
    def test_concat_heads(self):
        """Test concatenating heads back."""
        B, n_head, T, head_dim = 2, 4, 8, 16
        C = n_head * head_dim
        
        y = torch.randn(B, n_head, T, head_dim)
        
        # (B, n_head, T, head_dim) -> (B, T, n_head, head_dim) -> (B, T, C)
        y_concat = y.transpose(1, 2).contiguous().view(B, T, C)
        
        assert y_concat.shape == (B, T, C)


class TestFlashAttention:
    """Test using PyTorch's scaled_dot_product_attention (if available)."""
    
    @pytest.mark.skipif(
        not hasattr(F, 'scaled_dot_product_attention'),
        reason="Flash attention requires PyTorch >= 2.0"
    )
    def test_flash_attention(self):
        """Test using flash attention shortcut."""
        B, n_head, T, head_dim = 2, 4, 8, 16
        
        q = torch.randn(B, n_head, T, head_dim)
        k = torch.randn(B, n_head, T, head_dim)
        v = torch.randn(B, n_head, T, head_dim)
        
        # This is the optimized implementation
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True  # This enables causal masking
        )
        
        assert y.shape == (B, n_head, T, head_dim)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
