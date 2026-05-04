"""
Tests for the scale layer: fused attention, precision, DDP, and the 124M config.

The design rule is that the scale layer changes zero lines of the attention math.
test_flash_matches_manual is what enforces that rule: make_fast()'s fused kernel
and the barebones model.py's hand-written matmul path must produce the same
numbers from the same weights. Without it, "Flash Attention" would be a claim
about a code branch nobody had checked.

These run on CPU. F.scaled_dot_product_attention is available there, so the
equivalence and causality properties are testable without a GPU; only throughput
and bf16 need real CUDA hardware.
"""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from model import GPT, GPTConfig  # noqa: E402
from optimizations.model import FastCausalSelfAttention, estimate_mfu, make_fast  # noqa: E402

HAS_SDPA = hasattr(F, 'scaled_dot_product_attention')


# ============================================================================
# FUSED ATTENTION EQUIVALENCE
# ============================================================================

@pytest.mark.skipif(not HAS_SDPA, reason="needs PyTorch >= 2.0")
class TestFlashEquivalence:
    """Swapping to the fused kernel must not change the model's output."""

    @staticmethod
    def _model(**overrides):
        cfg = dict(block_size=64, vocab_size=65, n_layer=3, n_head=4,
                   n_embd=64, dropout=0.0, bias=False)
        cfg.update(overrides)
        torch.manual_seed(1337)
        return GPT(GPTConfig(**cfg)).eval()

    def test_make_fast_reclasses_every_block(self):
        model = self._model()
        assert all(type(b.attn).__name__ == 'CausalSelfAttention' for b in model.blocks)
        make_fast(model)
        assert all(isinstance(b.attn, FastCausalSelfAttention) for b in model.blocks)

    def test_flash_matches_manual(self):
        """Same weights, same input, both paths -> same logits and loss."""
        manual = self._model()
        idx = torch.randint(0, 65, (2, 32))
        with torch.no_grad():
            manual_logits, manual_loss = manual(idx, idx)

        # make_fast reclasses in place -- weights are identical by construction,
        # not by seeding two models and hoping.
        fast = self._model()
        fast.load_state_dict(manual.state_dict())
        make_fast(fast)
        with torch.no_grad():
            fast_logits, fast_loss = fast(idx, idx)

        assert torch.allclose(manual_logits, fast_logits, atol=1e-5), \
            f"max diff {(manual_logits - fast_logits).abs().max().item():.2e}"
        assert manual_loss.item() == pytest.approx(fast_loss.item(), abs=1e-5)

    def test_flash_is_still_causal(self):
        """Fused attention must mask the future as strictly as the manual path.

        Compare full-length logits from two inputs that differ ONLY at the last
        position. Every position before that must be bit-identical; if the fused
        kernel leaked future information, earlier rows would shift.

        Note the shape of the trap this avoids: perturbing the final token and
        then slicing it off both inputs hands the model two identical tensors, so
        the assertion would pass no matter what the attention does.
        """
        model = self._model()
        make_fast(model)

        x1 = torch.randint(0, 65, (1, 16))
        x2 = x1.clone()
        x2[0, -1] = (x2[0, -1] + 1) % 65   # perturb only the final token
        assert not torch.equal(x1, x2), "inputs must actually differ"

        # targets= forces logits at every position, not just the last one
        with torch.no_grad():
            y1, _ = model(x1, targets=x1)
            y2, _ = model(x2, targets=x2)
        assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-6), \
            "changing the last token altered an earlier prediction"
        # And the final position, which legitimately sees the change, must differ
        assert not torch.allclose(y1[:, -1], y2[:, -1], atol=1e-6), \
            "the perturbed position did not change; the test is not exercising it"

    def test_flash_gradients_match_manual(self):
        """Equivalence must hold in the backward pass, not just the forward."""
        idx = torch.randint(0, 65, (2, 32))
        grads = []
        for fast in (False, True):
            model = self._model()
            if fast:
                make_fast(model)
            _, loss = model(idx, idx)
            loss.backward()
            grads.append(model.wte.weight.grad.clone())
        assert torch.allclose(grads[0], grads[1], atol=1e-5), \
            f"max grad diff {(grads[0] - grads[1]).abs().max().item():.2e}"

    def test_flash_runs_under_nonzero_dropout(self):
        """The equivalence tests above all use dropout=0.0 -- the only
        configuration where exact equality is even meaningful, since SDPA's
        internal dropout and nn.Dropout draw independent masks and can never
        be bit-identical once dropout > 0. optimizations/train.py's own
        default is dropout=0.2 with make_fast() applied unconditionally, so
        that config was previously untested entirely. This can't assert
        equality; it asserts the fused path stays a valid probability model
        under the config that's actually run in training mode.
        """
        model = self._model(dropout=0.2)
        make_fast(model)
        model.train()
        idx = torch.randint(0, 65, (2, 32))
        logits, loss = model(idx, idx)
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        assert logits.shape == (2, 32, 65)


# ============================================================================
# get_lr / estimate_loss PARITY WITH train.py's CANONICAL COPY
# ============================================================================

class TestScaleLayerScheduleParity:
    """optimizations/train.py duplicates get_lr and estimate_loss rather than
    importing them (each docstring explains why), which means nothing enforces
    the copies stay in sync. train.py's own get_lr already drifted from
    gpt.py's once this way (see test_matches_gpt_py_schedule in
    tests/test_train.py) -- pin this third copy the same way.
    """

    @pytest.mark.parametrize('horizon', [200, 5000])
    def test_get_lr_matches_train_py(self, monkeypatch, horizon):
        import train as train_mod
        from optimizations import train as scale_train

        for mod in (train_mod, scale_train):
            monkeypatch.setattr(mod, 'warmup_iters', 100)
            monkeypatch.setattr(mod, 'lr_decay_iters', None)
            monkeypatch.setattr(mod, 'max_iters', horizon)
            monkeypatch.setattr(mod, 'learning_rate', 1e-3)
            monkeypatch.setattr(mod, 'min_lr', 1e-4)

        for it in (0, 1, 50, 99, 100, 101, horizon // 2, horizon - 1, horizon):
            assert scale_train.get_lr(it) == pytest.approx(train_mod.get_lr(it)), \
                f"schedules diverge at iter {it} (horizon {horizon})"

    def test_estimate_loss_matches_train_py_under_no_autocast(self):
        """With ctx as a no-op, optimizations.train.estimate_loss must reduce
        to exactly train.estimate_loss: same batches, same averaging."""
        import contextlib

        import train as train_mod
        from optimizations import train as scale_train

        cfg = dict(block_size=32, vocab_size=65, n_layer=2, n_head=2,
                   n_embd=64, dropout=0.0, bias=False)
        torch.manual_seed(1337)
        model = GPT(GPTConfig(**cfg))
        rng = np.random.default_rng(0)
        train_data = rng.integers(0, 65, size=2048).astype(np.uint16)
        val_data = rng.integers(0, 65, size=2048).astype(np.uint16)

        torch.manual_seed(0)
        expected = train_mod.estimate_loss(model, train_data, val_data,
                                           eval_iters=4, batch_size=2, block_size=32,
                                           device='cpu')
        torch.manual_seed(0)
        actual = scale_train.estimate_loss(model, train_data, val_data,
                                           eval_iters=4, batch_size=2, block_size=32,
                                           device='cpu', ctx=contextlib.nullcontext())
        assert actual == pytest.approx(expected)


# ============================================================================
# THE 124M CLAIM
# ============================================================================

class TestGPT2Config:
    """The '124M parameters' claim must be arithmetic, not aspiration."""

    @staticmethod
    def _settings():
        settings = {}
        exec(open(os.path.join(REPO, 'optimizations', 'config',
                               'train_gpt2_124m.py')).read(), settings)
        return settings

    def test_config_declares_gpt2_small_dimensions(self):
        s = self._settings()
        assert (s['n_layer'], s['n_head'], s['n_embd']) == (12, 12, 768)
        assert s['block_size'] == 1024

    def test_parameter_count_is_124m(self):
        s = self._settings()
        model = GPT(GPTConfig(n_layer=s['n_layer'], n_head=s['n_head'],
                              n_embd=s['n_embd'], block_size=s['block_size'],
                              vocab_size=50304, dropout=0.0, bias=s['bias']))
        n = model.get_num_params()   # non-embedding, the number GPT-2 is quoted by
        assert 123e6 < n < 125e6, f"{n:,} is not 124M"

    def test_vocab_padded_for_tensor_cores(self):
        """50257 -> 50304 is a multiple of 64: real speedup, no semantic change."""
        assert 50304 % 64 == 0
        assert 50304 >= 50257

    def test_requires_cuda_rather_than_faking_it(self):
        """bf16 does not exist on MPS; the config must say cuda."""
        s = self._settings()
        assert s['device'] == 'cuda'
        assert s['dtype'] == 'bfloat16'

    def test_lets_max_iters_control_the_horizon(self):
        """lr_decay_iters=None, or --max_iters won't anneal (see tests/test_train.py
        for the equivalent check on the barebones config/train_shakespeare.py)."""
        s = self._settings()
        assert s.get('lr_decay_iters') is None, \
            "optimizations/config/train_gpt2_124m.py hardcodes lr_decay_iters"


# ============================================================================
# MFU
# ============================================================================

class TestMFU:
    @staticmethod
    def _gpt2_124m():
        return GPT(GPTConfig(n_layer=12, n_head=12, n_embd=768, block_size=1024,
                             vocab_size=50304, dropout=0.0, bias=False))

    def test_mfu_is_a_sane_fraction_at_realistic_throughput(self):
        """~140k tokens/sec for 124M on one A100 should land at a sane MFU.

        That throughput is the published order of magnitude for this model size,
        and the formula puts it near 40% -- the range real training runs report.
        """
        mfu = estimate_mfu(self._gpt2_124m(), tokens_per_iter=491520, dt=3.5,
                           promised_flops=312e12)
        assert 0.2 < mfu < 0.6, mfu

    def test_mfu_exceeds_one_when_inputs_are_impossible(self):
        """Deliberately not clamped: MFU > 1 means an arithmetic error upstream.

        491k tokens in 0.5s would be 2.7x an A100's peak. Silently clamping to
        100% would hide the mistake; reporting >1 makes it obvious.
        """
        mfu = estimate_mfu(self._gpt2_124m(), tokens_per_iter=491520, dt=0.5,
                           promised_flops=312e12)
        assert mfu > 1.0, mfu

    def test_mfu_scales_inversely_with_time(self):
        model = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=64, block_size=32,
                              vocab_size=65))
        fast = estimate_mfu(model, 1000, 0.1, 1e12)
        slow = estimate_mfu(model, 1000, 0.2, 1e12)
        assert fast == pytest.approx(2 * slow)


# ============================================================================
# CHECKPOINT WRAPPERS
# ============================================================================

class TestCheckpointWrappers:
    """Neither wrapper may leak its key prefix into a saved checkpoint."""

    @staticmethod
    def _model():
        return GPT(GPTConfig(block_size=32, vocab_size=65, n_layer=2,
                             n_head=2, n_embd=64, dropout=0.0))

    def test_torch_compile_prefixes_state_dict_keys(self):
        """Premise for the test below: the wrapper really does add a prefix."""
        compiled = torch.compile(self._model())
        assert any(k.startswith('_orig_mod.') for k in compiled.state_dict())

    @pytest.mark.slow
    def test_optimizations_train_checkpoint_is_loadable_under_compile(self, tmp_path):
        """Run optimizations/train.py with compile_model=True and load the
        checkpoint it writes.

        Asserting the correct ordering inline in the test would be tautological --
        it would pass with the ordering reverted. This drives the real script,
        the only thing that can catch the regression: optimizations/config/
        train_gpt2_124m.py sets compile_model=True, so a wrong order makes the
        checkpoint from a full 124M run unloadable by sample.py.
        """
        if not os.path.exists(os.path.join(REPO, 'data/shakespeare/train.bin')):
            pytest.skip('run data/shakespeare/prepare.py first')
        out = tmp_path / 'out-compile'
        result = subprocess.run(
            [sys.executable, '-m', 'optimizations.train',
             '--device=cpu', '--dtype=float32', '--compile_model=True',
             '--max_iters=1', '--eval_interval=1', '--eval_iters=1', '--batch_size=2',
             '--block_size=32', '--n_layer=1', '--n_head=2', '--n_embd=64',
             '--log_interval=1', f'--out_dir={out}'],
            cwd=REPO, capture_output=True, text=True, timeout=900)
        assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]

        ckpt = torch.load(out / 'ckpt.pt', map_location='cpu', weights_only=False)
        assert not any(k.startswith('_orig_mod.') for k in ckpt['model']), \
            "compiled wrapper prefix leaked into the checkpoint"
        # The load sample.py performs must succeed
        GPT(GPTConfig(**ckpt['model_args'])).load_state_dict(ckpt['model'])


# ============================================================================
# DISTRIBUTED WIRING
# ============================================================================

class TestDistributed:
    def test_ddp_state_dict_keys_would_break_sample_py(self):
        """Why optimizations/train.py checkpoints raw_model and not the DDP wrapper.

        A DDP-wrapped state_dict prefixes every key with 'module.', which
        load_state_dict on a bare GPT rejects. This pins the reason.
        """
        model = GPT(GPTConfig(block_size=32, vocab_size=65, n_layer=2,
                              n_head=2, n_embd=64, dropout=0.0))
        wrapped_keys = {f'module.{k}' for k in model.state_dict()}
        with pytest.raises(RuntimeError, match='Missing key|Unexpected key'):
            model.load_state_dict({k: torch.zeros(1) for k in wrapped_keys})

    def test_grad_accum_must_divide_by_world_size(self):
        """optimizations/train.py asserts this so N ranks do not silently train
        on N x tokens."""
        settings = {}
        exec(open(os.path.join(REPO, 'optimizations', 'config',
                               'train_gpt2_124m.py')).read(), settings)
        accum = settings['gradient_accumulation_steps']
        for world_size in (1, 2, 4, 8):
            assert accum % world_size == 0, \
                f"accum={accum} not divisible by world_size={world_size}"

    @pytest.mark.slow
    def test_ddp_runs_end_to_end_on_cpu(self, tmp_path):
        """Two gloo ranks must complete real steps and write one usable checkpoint.

        Exercises init_process_group, the DDP wrapper, gradient sync on the final
        micro-step, accumulation divided by world size, rank-0-only logging and
        checkpointing, and destroy_process_group -- the whole distributed path,
        with no GPU. nccl vs gloo is the only difference from the rented run.

        Ranks are launched by setting RANK/LOCAL_RANK/WORLD_SIZE/MASTER_* directly
        rather than via torchrun, whose elastic rendezvous cannot resolve a macOS
        .local hostname. Those env vars are the whole contract torchrun provides,
        so this covers the same code path.
        """
        if not os.path.exists(os.path.join(REPO, 'data/shakespeare/train.bin')):
            pytest.skip('run data/shakespeare/prepare.py first')

        import socket
        with socket.socket() as s:          # let the OS pick a free port
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]

        out = tmp_path / 'out-ddp'
        argv = [sys.executable, '-m', 'optimizations.train',
                '--device=cpu', '--dtype=float32', '--compile_model=False',
                '--max_iters=2', '--eval_interval=2', '--eval_iters=1', '--batch_size=2',
                '--block_size=32', '--n_layer=2', '--n_head=2', '--n_embd=64',
                '--gradient_accumulation_steps=2', '--log_interval=1',
                f'--out_dir={out}']
        base_env = {**os.environ, 'MASTER_ADDR': '127.0.0.1',
                    'MASTER_PORT': str(port), 'WORLD_SIZE': '2'}

        worker = subprocess.Popen(
            argv, cwd=REPO, env={**base_env, 'RANK': '1', 'LOCAL_RANK': '1'},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            rank0 = subprocess.run(
                argv, cwd=REPO, env={**base_env, 'RANK': '0', 'LOCAL_RANK': '0'},
                capture_output=True, text=True, timeout=300)
            worker_out = worker.communicate(timeout=120)[0]
        finally:
            if worker.poll() is None:
                worker.kill()

        assert rank0.returncode == 0, (rank0.stdout + rank0.stderr)[-3000:]
        assert worker.returncode == 0, worker_out[-2000:]
        assert 'world size 2' in rank0.stdout, rank0.stdout[-2000:]
        # accum 2 // world 2 == 1, so 1 * batch 2 * block 32 * world 2 == 128
        assert 'tokens per iteration: 128' in rank0.stdout, rank0.stdout[-2000:]
        # Rank 1 must stay silent. This is the only observable that distinguishes
        # master-only logging: both ranks share out_dir, so if the rank guard were
        # removed they would write byte-identical content to the same log.csv and
        # no file-level assertion could tell the difference. The eval line is what
        # a non-master rank would emit.
        assert 'tokens per iteration' not in worker_out
        assert '| train ' not in worker_out, \
            f"non-master rank ran the eval/log block:\n{worker_out[-1500:]}"

        rows = (out / 'log.csv').read_text().strip().splitlines()
        assert rows[0].startswith('iter,'), rows[0]
        iters = [r.split(',')[0] for r in rows[1:]]
        assert iters == ['0', '2'], f"expected one row per eval from rank 0, got {iters}"

        ckpt_path = out / 'ckpt.pt'
        assert ckpt_path.exists(), 'rank 0 wrote no checkpoint'
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        assert not any(k.startswith('module.') for k in ckpt['model']), \
            "checkpoint carries DDP 'module.' prefixes; sample.py cannot load it"
        # And it must actually load into a bare GPT, which is what sample.py does
        GPT(GPTConfig(**ckpt['model_args'])).load_state_dict(ckpt['model'])


# ============================================================================
# HONEST REFUSALS
# ============================================================================

def test_low_precision_refused_off_cuda():
    """Requesting bf16 on MPS/CPU must fail loudly, not silently run fp32.

    Silently ignoring the request is how a run ends up reported as 'mixed
    precision' when it was float32 throughout.
    """
    result = subprocess.run(
        [sys.executable, '-m', 'optimizations.train',
         '--device=cpu', '--dtype=bfloat16', '--compile_model=False',
         '--max_iters=1', '--eval_iters=1'],
        cwd=REPO, capture_output=True, text=True, timeout=300)
    assert result.returncode != 0
    assert 'requires CUDA' in result.stdout + result.stderr


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
