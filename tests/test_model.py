"""
Unit tests for the Model components.
Run: pytest tests/test_model.py -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import torch
from model import GPTConfig, LayerNorm, CausalSelfAttention, MLP, Block, GPT


@pytest.fixture
def config():
    """Create a small config for testing."""
    return GPTConfig(
        block_size=32,
        vocab_size=65,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.0,
        bias=False,
    )


class TestLayerNorm:
    """Tests for custom LayerNorm."""
    
    def test_output_shape(self, config):
        """LayerNorm should preserve input shape."""
        ln = LayerNorm(config.n_embd, bias=False)
        x = torch.randn(2, 8, config.n_embd)
        y = ln(x)
        assert y.shape == x.shape
    
    def test_normalized(self, config):
        """Output should be normalized (mean≈0, std≈1)."""
        ln = LayerNorm(config.n_embd, bias=False)
        x = torch.randn(2, 8, config.n_embd) * 10 + 5
        y = ln(x)
        assert torch.abs(y.mean()) < 0.1
        assert torch.abs(y.std() - 1.0) < 0.1


class TestCausalSelfAttention:
    """Tests for CausalSelfAttention."""
    
    def test_output_shape(self, config):
        """Attention output should have same shape as input."""
        attn = CausalSelfAttention(config)
        x = torch.randn(2, 16, config.n_embd)
        y = attn(x)
        assert y.shape == x.shape
    
    def test_causal_mask(self, config):
        """Attention should be causal (can't look ahead)."""
        attn = CausalSelfAttention(config)
        attn.eval()
        
        # Create input where position 0 is different
        x1 = torch.randn(1, 8, config.n_embd)
        x2 = x1.clone()
        x2[0, 7, :] = torch.randn(config.n_embd)  # Change last position
        
        y1 = attn(x1)
        y2 = attn(x2)
        
        # Output at position 0 should be identical (can't see position 7)
        assert torch.allclose(y1[0, 0, :], y2[0, 0, :], atol=1e-5)


class TestMLP:
    """Tests for MLP block."""
    
    def test_output_shape(self, config):
        """MLP should preserve input shape."""
        mlp = MLP(config)
        x = torch.randn(2, 8, config.n_embd)
        y = mlp(x)
        assert y.shape == x.shape


class TestBlock:
    """Tests for transformer Block."""
    
    def test_output_shape(self, config):
        """Block should preserve input shape."""
        block = Block(config)
        x = torch.randn(2, 8, config.n_embd)
        y = block(x)
        assert y.shape == x.shape


class TestGPT:
    """Tests for full GPT model."""
    
    def test_forward_no_targets(self, config):
        """Forward without targets (inference)."""
        model = GPT(config)
        idx = torch.randint(0, config.vocab_size, (2, 16))
        logits, loss = model(idx)
        
        # Without targets, only get logits for last position
        assert logits.shape == (2, 1, config.vocab_size)
        assert loss is None
    
    def test_forward_with_targets(self, config):
        """Forward with targets (training)."""
        model = GPT(config)
        idx = torch.randint(0, config.vocab_size, (2, 16))
        logits, loss = model(idx, targets=idx)
        
        # With targets, get logits for all positions
        assert logits.shape == (2, 16, config.vocab_size)
        assert loss is not None
        assert loss.item() > 0
    
    def test_generate(self, config):
        """Test text generation."""
        model = GPT(config)
        model.eval()
        
        idx = torch.randint(0, config.vocab_size, (1, 5))
        with torch.no_grad():
            generated = model.generate(idx, max_new_tokens=10)
        
        assert generated.shape == (1, 15)  # 5 + 10
    
    def test_parameter_count(self, config):
        """Model should have expected parameter count."""
        model = GPT(config)
        n_params = model.get_num_params()
        assert n_params > 0
        print(f"Model has {n_params:,} parameters")

    def test_mask_buffer_absent_from_state_dict(self, config):
        """The causal mask is derivable from block_size, so it must not be saved.

        Core hygiene, not a scale concern: every checkpoint would otherwise carry
        redundant, fully-derivable data.
        """
        sd = GPT(config).state_dict()
        assert not [k for k in sd if k.endswith('.mask')]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
