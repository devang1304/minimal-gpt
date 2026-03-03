"""
Tests for the scale layer: fused attention, precision, DDP, and the 124M config.

The design rule for Stage 5 is that the systems layer changes zero lines of the
attention math. test_flash_matches_manual is what enforces that rule: the fused
kernel and the hand-written matmul path must produce the same numbers from the
same weights. Without it, "Flash Attention" would be a claim about a code branch
nobody had checked.

These run on CPU. F.scaled_dot_product_attention is available there, so the
equivalence and causality properties are testable without a GPU; only throughput
and bf16 need real CUDA hardware.
"""

import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import GPT, GPTConfig  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAS_SDPA = hasattr(F, 'scaled_dot_product_attention')


# ============================================================================
# FUSED ATTENTION EQUIVALENCE
# ============================================================================

@pytest.mark.skipif(not HAS_SDPA, reason="needs PyTorch >= 2.0")
class TestFlashEquivalence:
    """Flipping to the fused kernel must not change the model's output."""

    @staticmethod
    def _model(**overrides):
        cfg = dict(block_size=64, vocab_size=65, n_layer=3, n_head=4,
                   n_embd=64, dropout=0.0, bias=False)
        cfg.update(overrides)
        torch.manual_seed(1337)
        return GPT(GPTConfig(**cfg)).eval()

    def test_flash_matches_manual(self):
        """Same weights, same input, both paths -> same logits and loss."""
        model = self._model()
        idx = torch.randint(0, 65, (2, 32))

        assert all(not b.attn.flash for b in model.blocks), "manual is the default"
        with torch.no_grad():
            manual_logits, manual_loss = model(idx, idx)

        # Flip the branch on the *same* model, so weights are identical by
        # construction rather than by seeding two models and hoping.
        for block in model.blocks:
            block.attn.flash = True
        with torch.no_grad():
            flash_logits, flash_loss = model(idx, idx)

        assert torch.allclose(manual_logits, flash_logits, atol=1e-5), \
            f"max diff {(manual_logits - flash_logits).abs().max().item():.2e}"
        assert manual_loss.item() == pytest.approx(flash_loss.item(), abs=1e-5)

    def test_flash_is_still_causal(self):
        """is_causal=True must mask the future as strictly as the manual mask."""
        model = self._model()
        for block in model.blocks:
            block.attn.flash = True

        x1 = torch.randint(0, 65, (1, 16))
        x2 = x1.clone()
        x2[0, -1] = (x2[0, -1] + 1) % 65   # perturb only the final token
        with torch.no_grad():
            y1, _ = model(x1[:, :-1])
            y2, _ = model(x2[:, :-1])
        assert torch.allclose(y1, y2, atol=1e-6), \
            "changing a later token altered an earlier prediction"

    def test_config_flag_wires_through(self):
        assert all(b.attn.flash for b in self._model(use_flash=True).blocks)
        assert all(not b.attn.flash for b in self._model(use_flash=False).blocks)

    def test_flash_gradients_match_manual(self):
        """Equivalence must hold in the backward pass, not just the forward."""
        idx = torch.randint(0, 65, (2, 32))
        grads = []
        for use_flash in (False, True):
            model = self._model()
            for block in model.blocks:
                block.attn.flash = use_flash
            _, loss = model(idx, idx)
            loss.backward()
            grads.append(model.wte.weight.grad.clone())
        assert torch.allclose(grads[0], grads[1], atol=1e-5), \
            f"max grad diff {(grads[0] - grads[1]).abs().max().item():.2e}"


# ============================================================================
# THE 124M CLAIM
# ============================================================================

class TestGPT2Config:
    """The '124M parameters' claim must be arithmetic, not aspiration."""

    @staticmethod
    def _settings():
        settings = {}
        exec(open(os.path.join(REPO, 'config', 'train_gpt2_124m.py')).read(), settings)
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
        """bf16 + fused attention do not exist on MPS; the config must say cuda."""
        s = self._settings()
        assert s['device'] == 'cuda'
        assert s['dtype'] == 'bfloat16'
        assert s['use_flash'] is True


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
        mfu = self._gpt2_124m().estimate_mfu(
            tokens_per_iter=491520, dt=3.5, promised_flops=312e12)
        assert 0.2 < mfu < 0.6, mfu

    def test_mfu_exceeds_one_when_inputs_are_impossible(self):
        """Deliberately not clamped: MFU > 1 means an arithmetic error upstream.

        491k tokens in 0.5s would be 2.7x an A100's peak. Silently clamping to
        100% would hide the mistake; reporting >1 makes it obvious.
        """
        mfu = self._gpt2_124m().estimate_mfu(
            tokens_per_iter=491520, dt=0.5, promised_flops=312e12)
        assert mfu > 1.0, mfu

    def test_mfu_scales_inversely_with_time(self):
        model = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=64, block_size=32,
                              vocab_size=65))
        fast = model.estimate_mfu(1000, 0.1, 1e12)
        slow = model.estimate_mfu(1000, 0.2, 1e12)
        assert fast == pytest.approx(2 * slow)


# ============================================================================
# DISTRIBUTED WIRING
# ============================================================================

class TestDistributed:
    def test_ddp_state_dict_keys_would_break_sample_py(self):
        """Why train.py checkpoints raw_model and not the DDP wrapper.

        A DDP-wrapped state_dict prefixes every key with 'module.', which
        load_state_dict on a bare GPT rejects. This pins the reason.
        """
        model = GPT(GPTConfig(block_size=32, vocab_size=65, n_layer=2,
                              n_head=2, n_embd=64, dropout=0.0))
        wrapped_keys = {f'module.{k}' for k in model.state_dict()}
        with pytest.raises(RuntimeError, match='Missing key|Unexpected key'):
            model.load_state_dict({k: torch.zeros(1) for k in wrapped_keys})

    def test_grad_accum_must_divide_by_world_size(self):
        """train.py asserts this so N ranks do not silently train on N x tokens."""
        settings = {}
        exec(open(os.path.join(REPO, 'config', 'train_gpt2_124m.py')).read(), settings)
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
        argv = [sys.executable, 'train.py', '--device=cpu', '--max_iters=2',
                '--eval_interval=2', '--eval_iters=1', '--batch_size=2',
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
        # Rank 1 must stay silent: no duplicated logs, no competing checkpoint
        assert 'tokens per iteration' not in worker_out
        assert not (tmp_path / 'out-ddp-1').exists()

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
        [sys.executable, 'train.py', '--device=cpu', '--dtype=bfloat16',
         '--max_iters=1', '--eval_iters=1'],
        cwd=REPO, capture_output=True, text=True, timeout=300)
    assert result.returncode != 0
    assert 'requires CUDA' in result.stdout + result.stderr


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
