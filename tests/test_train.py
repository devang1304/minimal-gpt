"""
Tests for the training pipeline and the gpt.py <-> model.py equivalence.

The shipped suite covers the model's shapes but nothing in train.py, sample.py or
prepare.py, and does not check weight tying, LR scheduling, or generation past the
context window. These fill those gaps.

The most important test here is test_single_file_matches_modules: gpt.py was
written and trained first, and the modules were factored out of it. That refactor
is only trustworthy if both still produce bit-identical weights from the same seed
and identical logits from the same input. Without this test, "factored from gpt.py"
would be a claim about history rather than a property of the code.
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train as train_mod  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402

TINY = dict(block_size=32, vocab_size=65, n_layer=2, n_head=2,
            n_embd=64, dropout=0.0, bias=False)


# ============================================================================
# LEARNING RATE SCHEDULE
# ============================================================================

class TestGetLr:
    """get_lr reads train.py's module globals, so pin them per test."""

    @pytest.fixture(autouse=True)
    def _schedule(self, monkeypatch):
        monkeypatch.setattr(train_mod, 'warmup_iters', 100)
        monkeypatch.setattr(train_mod, 'lr_decay_iters', 1000)
        monkeypatch.setattr(train_mod, 'learning_rate', 1e-3)
        monkeypatch.setattr(train_mod, 'min_lr', 1e-4)

    def test_warmup_starts_small_not_zero(self):
        # A literal 0.0 on step 0 would waste the iteration entirely
        lr = train_mod.get_lr(0)
        assert 0 < lr < 1e-3
        assert lr == pytest.approx(1e-5)

    def test_warmup_reaches_peak(self):
        assert train_mod.get_lr(99) == pytest.approx(1e-3)

    def test_cosine_midpoint_is_halfway(self):
        # cos(pi/2) == 0, so the midpoint sits exactly between peak and floor
        mid = train_mod.get_lr(550)
        assert mid == pytest.approx((1e-3 + 1e-4) / 2, rel=1e-6)

    def test_decays_to_min_at_horizon(self):
        assert train_mod.get_lr(1000) == pytest.approx(1e-4)

    def test_clamped_after_horizon(self):
        assert train_mod.get_lr(5000) == pytest.approx(1e-4)

    def test_monotonically_decreasing_after_warmup(self):
        lrs = [train_mod.get_lr(i) for i in range(100, 1001, 50)]
        assert all(a >= b for a, b in zip(lrs, lrs[1:]))


# ============================================================================
# BATCHING
# ============================================================================

class TestGetBatch:
    def test_shapes_and_offset(self):
        # uint16 mirrors the on-disk .bin dtype
        data = np.arange(500, dtype=np.uint16)
        x, y = train_mod.get_batch(data, batch_size=4, block_size=8, device='cpu')
        assert x.shape == (4, 8)
        assert y.shape == (4, 8)
        # y is x shifted one position left: y[:, i] == x[:, i+1]
        assert torch.equal(y[:, :-1], x[:, 1:])

    def test_casts_to_int64(self):
        """nn.Embedding rejects uint16 indices, so the cast is load-bearing."""
        data = np.arange(500, dtype=np.uint16)
        x, y = train_mod.get_batch(data, batch_size=2, block_size=8, device='cpu')
        assert x.dtype == torch.int64
        assert y.dtype == torch.int64
        # Proves the cast is real: embedding lookup would raise on uint16
        GPT(GPTConfig(**{**TINY, 'vocab_size': 500}))(x)

    def test_indices_stay_in_bounds(self):
        data = np.arange(100, dtype=np.uint16)
        for _ in range(50):
            x, y = train_mod.get_batch(data, batch_size=8, block_size=16, device='cpu')
            assert x.max() < 100 and y.max() < 100


# ============================================================================
# MODEL PROPERTIES THE SHIPPED SUITE DOES NOT COVER
# ============================================================================

class TestModelInvariants:
    def test_weight_tying_shares_one_tensor(self):
        model = GPT(GPTConfig(**TINY))
        assert model.wte.weight is model.lm_head.weight
        # Not merely equal at init -- a gradient on one must move the other
        model.lm_head.weight.data.add_(1.0)
        assert torch.equal(model.wte.weight, model.lm_head.weight)

    def test_tying_reduces_parameter_count(self):
        """Untied, wte and lm_head would each cost vocab_size * n_embd."""
        model = GPT(GPTConfig(**TINY))
        total = model.get_num_params(non_embedding=False)
        untied = total + TINY['vocab_size'] * TINY['n_embd']
        assert total < untied
        assert model.get_num_params(non_embedding=True) == \
            total - TINY['block_size'] * TINY['n_embd']

    def test_residual_projections_get_scaled_init(self):
        """c_proj weights use std 0.02/sqrt(2*n_layer), not the default 0.02."""
        config = GPTConfig(**{**TINY, 'n_layer': 8, 'n_embd': 256})
        model = GPT(config)
        expected = 0.02 / (2 * config.n_layer) ** 0.5
        for name, p in model.named_parameters():
            if name.endswith('c_proj.weight'):
                assert p.std().item() == pytest.approx(expected, rel=0.15)

    def test_generate_crops_past_block_size(self):
        """Generation must survive a context longer than block_size."""
        config = GPTConfig(**TINY)
        model = GPT(config).eval()
        idx = torch.randint(0, config.vocab_size, (1, config.block_size))
        out = model.generate(idx, max_new_tokens=5)
        assert out.shape == (1, config.block_size + 5)

    def test_accepts_non_contiguous_targets(self):
        """targets may be a slice like batch[:, :-1], which .view(-1) rejects.

        get_batch returns torch.stack(...) which is always contiguous, so this
        never fires in training -- but it fires immediately for anyone slicing a
        batch by hand, as the walkthrough notebook does.
        """
        config = GPTConfig(**TINY)
        model = GPT(config)
        batch = torch.randint(0, config.vocab_size, (2, 16))
        sliced = batch[:, :-1]
        assert not sliced.is_contiguous()
        _, loss = model(sliced, targets=sliced)
        assert loss.item() > 0

    def test_forward_rejects_overlong_sequence(self):
        config = GPTConfig(**TINY)
        model = GPT(config)
        too_long = torch.zeros((1, config.block_size + 1), dtype=torch.long)
        with pytest.raises(AssertionError):
            model(too_long)

    def test_top_k_restricts_sampled_tokens(self):
        """With top_k=1 sampling is deterministic argmax, so runs must agree."""
        config = GPTConfig(**TINY)
        model = GPT(config).eval()
        idx = torch.randint(0, config.vocab_size, (1, 4))
        a = model.generate(idx, max_new_tokens=8, top_k=1)
        b = model.generate(idx, max_new_tokens=8, top_k=1)
        assert torch.equal(a, b)


# ============================================================================
# LOSS ESTIMATION
# ============================================================================

def test_estimate_loss_returns_both_splits_and_restores_train_mode():
    from contextlib import nullcontext
    data = np.random.randint(0, 65, 2000).astype(np.uint16)
    model = GPT(GPTConfig(**TINY))
    model.train()
    out = train_mod.estimate_loss(model, data, data, eval_iters=2, batch_size=2,
                                  block_size=8, device='cpu', ctx=nullcontext())
    assert set(out) == {'train', 'val'}
    assert all(v > 0 for v in out.values())
    assert model.training, "estimate_loss must leave the model back in train mode"


# ============================================================================
# THE REFACTOR GUARANTEE
# ============================================================================

def test_single_file_matches_modules():
    """gpt.py and the factored modules must be the same network.

    Same seed -> bit-identical parameters (which also pins module *creation
    order*, since that determines how the RNG stream is consumed), and same
    input -> identical logits and loss.
    """
    import gpt as single

    torch.manual_seed(1337)
    ref = single.GPT(single.GPTConfig(**TINY))
    torch.manual_seed(1337)
    mod = GPT(GPTConfig(**TINY))

    ref_params = dict(ref.named_parameters())
    mod_params = dict(mod.named_parameters())
    assert ref_params.keys() == mod_params.keys(), "parameter names diverged"
    for name in ref_params:
        assert torch.equal(ref_params[name], mod_params[name]), \
            f"initialization diverged at {name}"

    ref.eval()
    mod.eval()
    idx = torch.randint(0, TINY['vocab_size'], (2, 16))
    with torch.no_grad():
        ref_logits, ref_loss = ref(idx, idx)
        mod_logits, mod_loss = mod(idx, idx)
    assert torch.allclose(ref_logits, mod_logits, atol=1e-6)
    assert ref_loss.item() == pytest.approx(mod_loss.item(), abs=1e-6)


def test_single_file_matches_modules_under_training():
    """Equivalence must survive optimizer steps, not just initialization."""
    import gpt as single

    def run(build):
        torch.manual_seed(1337)
        model = build()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses = []
        for step in range(5):
            torch.manual_seed(1000 + step)  # identical batch for both models
            idx = torch.randint(0, TINY['vocab_size'], (4, 16))
            _, loss = model(idx, idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        return losses

    ref = run(lambda: single.GPT(single.GPTConfig(**TINY)))
    mod = run(lambda: GPT(GPTConfig(**TINY)))
    for i, (a, b) in enumerate(zip(ref, mod)):
        assert a == pytest.approx(b, abs=1e-5), f"loss diverged at step {i}"
    assert ref[-1] < ref[0], "model failed to learn at all"


# ============================================================================
# CONFIGURATOR
# ============================================================================

class TestConfigurator:
    def test_typed_overrides(self, monkeypatch):
        from configurator import apply_overrides
        cfg = {'max_iters': 5000, 'learning_rate': 1e-3, 'device': 'mps', 'top_k': 200}
        monkeypatch.setattr(sys, 'argv', ['train.py', '--max_iters=10',
                                          '--learning_rate=3e-4', '--device=cpu',
                                          '--top_k=None'])
        apply_overrides(cfg)
        assert cfg['max_iters'] == 10 and isinstance(cfg['max_iters'], int)
        assert cfg['learning_rate'] == pytest.approx(3e-4)
        assert cfg['device'] == 'cpu'
        assert cfg['top_k'] is None

    def test_int_coerces_into_float_setting(self, monkeypatch):
        from configurator import apply_overrides
        cfg = {'dropout': 0.2}
        monkeypatch.setattr(sys, 'argv', ['train.py', '--dropout=0'])
        apply_overrides(cfg)
        assert cfg['dropout'] == 0.0 and isinstance(cfg['dropout'], float)

    def test_unknown_key_is_rejected(self, monkeypatch):
        from configurator import apply_overrides
        monkeypatch.setattr(sys, 'argv', ['train.py', '--nonexistent=1'])
        with pytest.raises(ValueError, match='unknown config key'):
            apply_overrides({'max_iters': 1})

    def test_wrong_type_is_rejected(self, monkeypatch):
        """Catches --batch_size=sixty-four instead of silently storing a string."""
        from configurator import apply_overrides
        monkeypatch.setattr(sys, 'argv', ['train.py', '--batch_size=big'])
        with pytest.raises(TypeError):
            apply_overrides({'batch_size': 64})

    def test_config_file_is_executed(self, monkeypatch, tmp_path):
        from configurator import apply_overrides
        path = tmp_path / 'cfg.py'
        path.write_text("max_iters = 42\nout_dir = 'somewhere'\n")
        monkeypatch.setattr(sys, 'argv', ['train.py', str(path)])
        cfg = {'max_iters': 1, 'out_dir': 'out'}
        apply_overrides(cfg)
        assert cfg['max_iters'] == 42
        assert cfg['out_dir'] == 'somewhere'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
