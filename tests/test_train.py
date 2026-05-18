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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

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

    def test_decay_horizon_follows_max_iters_when_unset(self, monkeypatch):
        """lr_decay_iters=None must decay over max_iters, not a stale constant.

        Otherwise `--max_iters=200` alone trains at ~99.9% of peak LR the whole
        way and never anneals, because the decay horizon stayed at 5000.
        """
        monkeypatch.setattr(train_mod, 'lr_decay_iters', None)
        monkeypatch.setattr(train_mod, 'max_iters', 200)
        assert train_mod.get_lr(200) == pytest.approx(1e-4)

    def test_zero_width_decay_window_does_not_crash(self, monkeypatch):
        """horizon == warmup_iters must clamp to min_lr, not divide by zero.

        Making the horizon follow max_iters put a user-controlled value in the
        cosine denominator: `--max_iters=100` with the default 100-step warmup
        leaves no decay window, and the run died at its final iteration -- after
        the last eval, so the checkpoint was lost too.
        """
        monkeypatch.setattr(train_mod, 'lr_decay_iters', None)
        monkeypatch.setattr(train_mod, 'warmup_iters', 100)
        monkeypatch.setattr(train_mod, 'max_iters', 100)
        assert train_mod.get_lr(99) == pytest.approx(1e-3)   # last warmup step
        assert train_mod.get_lr(100) == pytest.approx(1e-4)  # used to raise
        assert train_mod.get_lr(101) == pytest.approx(1e-4)

    def test_horizon_shorter_than_warmup_does_not_crash(self, monkeypatch):
        """A misconfigured horizon shorter than warmup must degrade sanely.

        Warmup still takes precedence while it lasts, then the LR clamps to min_lr
        rather than evaluating a negative-width cosine window.
        """
        monkeypatch.setattr(train_mod, 'lr_decay_iters', None)
        monkeypatch.setattr(train_mod, 'warmup_iters', 100)
        monkeypatch.setattr(train_mod, 'max_iters', 10)
        assert train_mod.get_lr(50) == pytest.approx(1e-3 * 51 / 100)  # still warming
        assert train_mod.get_lr(100) == pytest.approx(1e-4)            # then clamped
        assert train_mod.get_lr(500) == pytest.approx(1e-4)

    def test_zero_warmup_does_not_divide_by_zero(self, monkeypatch):
        monkeypatch.setattr(train_mod, 'warmup_iters', 0)
        monkeypatch.setattr(train_mod, 'lr_decay_iters', None)
        monkeypatch.setattr(train_mod, 'max_iters', 100)
        assert train_mod.get_lr(0) == pytest.approx(1e-3)   # straight to peak

    def test_shipped_configs_let_max_iters_control_the_horizon(self):
        """The barebones config must leave lr_decay_iters=None, or --max_iters
        won't anneal.

        Changing only train.py's module default was not enough: the documented
        invocation goes through a config file, and a hardcoded horizon there kept
        short runs pinned near peak LR. (optimizations/config/train_gpt2_124m.py
        gets the same check in optimizations/tests/test_scale.py -- this file
        stays free of any dependency on optimizations/, deletable independently.)
        """
        path = os.path.join(REPO_ROOT, 'config', 'train_shakespeare.py')
        settings = {}
        exec(open(path).read(), settings)
        assert settings.get('lr_decay_iters') is None, \
            f"{path} hardcodes lr_decay_iters, breaking --max_iters"

    def test_explicit_decay_horizon_still_wins(self, monkeypatch):
        monkeypatch.setattr(train_mod, 'lr_decay_iters', 1000)
        monkeypatch.setattr(train_mod, 'max_iters', 200)
        # Not annealed at 200, because the configured horizon is 1000
        assert train_mod.get_lr(200) > 5e-4

    @pytest.mark.parametrize('horizon', [200, 5000])
    def test_matches_gpt_py_schedule(self, monkeypatch, horizon):
        """gpt.py and train.py are presented as the same schedule; pin that.

        test_single_file_matches_modules pins the network numerically, but nothing
        pinned the LR schedule -- and the two had drifted for short runs, because
        train.py decayed over a fixed lr_decay_iters while gpt.py decays over
        MAX_ITERS.
        """
        import gpt as single

        # Same hyperparameters on both sides, restored automatically afterwards
        monkeypatch.setattr(train_mod, 'warmup_iters', 100)
        monkeypatch.setattr(train_mod, 'lr_decay_iters', None)
        monkeypatch.setattr(train_mod, 'max_iters', horizon)
        monkeypatch.setattr(train_mod, 'learning_rate', 1e-3)
        monkeypatch.setattr(train_mod, 'min_lr', 1e-4)
        monkeypatch.setattr(single, 'WARMUP_ITERS', 100)
        monkeypatch.setattr(single, 'MAX_ITERS', horizon)
        monkeypatch.setattr(single, 'LEARNING_RATE', 1e-3)
        monkeypatch.setattr(single, 'MIN_LR', 1e-4)

        for it in (0, 1, 50, 99, 100, 101, horizon // 2, horizon - 1, horizon):
            assert train_mod.get_lr(it) == pytest.approx(single.get_lr(it)), \
                f"schedules diverge at iter {it} (horizon {horizon})"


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
    data = np.random.randint(0, 65, 2000).astype(np.uint16)
    model = GPT(GPTConfig(**TINY))
    model.train()
    out = train_mod.estimate_loss(model, data, data, eval_iters=2, batch_size=2,
                                  block_size=8, device='cpu')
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
#
# configurator.py trusts the caller: a config file is arbitrary local Python (no
# unknown-key detection), and a --key=value override only coerces int-into-float
# (no bool/type guards). That is deliberate -- "trust the caller; this is a
# research script" -- so these tests cover the mechanism, not defenses against
# misuse.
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
        """The one guard that stays: a flag matching no declared setting at all
        is almost certainly a typo, and this check is a single dict lookup."""
        from configurator import apply_overrides
        monkeypatch.setattr(sys, 'argv', ['train.py', '--nonexistent=1'])
        with pytest.raises(ValueError, match='unknown config key'):
            apply_overrides({'max_iters': 1})

    def test_bool_override_works_like_any_other_value(self, monkeypatch):
        from configurator import apply_overrides
        cfg = {'bias': False}
        monkeypatch.setattr(sys, 'argv', ['train.py', '--bias=True'])
        apply_overrides(cfg)
        assert cfg['bias'] is True

    def test_none_default_accepts_a_real_value(self, monkeypatch):
        """lr_decay_iters and sample.py's dataset both default to None; a
        --key=value override must still be able to set them to something real."""
        from configurator import apply_overrides
        cfg = {'lr_decay_iters': None, 'dataset': None}
        monkeypatch.setattr(sys, 'argv', ['train.py', '--lr_decay_iters=1000',
                                          '--dataset=openwebtext'])
        apply_overrides(cfg)
        assert cfg['lr_decay_iters'] == 1000 and cfg['dataset'] == 'openwebtext'

    def test_config_file_is_executed(self, monkeypatch, tmp_path):
        from configurator import apply_overrides
        path = tmp_path / 'cfg.py'
        path.write_text("max_iters = 42\nout_dir = 'somewhere'\n")
        monkeypatch.setattr(sys, 'argv', ['train.py', str(path)])
        cfg = {'max_iters': 1, 'out_dir': 'out'}
        apply_overrides(cfg)
        assert cfg['max_iters'] == 42
        assert cfg['out_dir'] == 'somewhere'

    def test_config_file_may_import_and_define_helpers(self, monkeypatch, tmp_path):
        """No unknown-key detection means a config file really is arbitrary
        Python -- an import or a helper def is never mistaken for a setting."""
        from configurator import apply_overrides
        path = tmp_path / 'cfg.py'
        path.write_text("import math\n"
                        "def double(x): return 2 * x\n"
                        "n_layer = double(3) + int(math.sqrt(4))\n")
        monkeypatch.setattr(sys, 'argv', ['train.py', str(path)])
        cfg = {'n_layer': 6}
        apply_overrides(cfg)
        assert cfg['n_layer'] == 8


# ============================================================================
# NO SCALE FLAGS IN THE BAREBONES CORE
# ============================================================================

def test_no_scale_config_in_barebones_train():
    """model.py/train.py must carry zero optimization flags.

    DDP, torch.compile, dtype/autocast and MFU all live in optimizations/ now;
    a flag for any of them reappearing here is a sign the split leaked.
    """
    removed = ('use_flash', 'dtype', 'compile_model', 'promised_flops')
    for name in removed:
        assert not hasattr(train_mod, name), f"train.py should not declare {name!r}"
    cfg = GPTConfig(**TINY)
    assert not hasattr(cfg, 'use_flash')
    model = GPT(cfg)
    assert not hasattr(model.blocks[0].attn, 'flash')
    assert not hasattr(model, 'estimate_mfu')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
