"""
Tests for optimizations/bench.py.

A review found four defects in this file when it lived at the repo root --
including one that multiplied throughput by WORLD_SIZE while containing no
distributed code, fabricating near-linear multi-GPU scaling in the very harness
whose docstring says unearned numbers must not be published. A benchmark that
reports wrong numbers confidently is worse than no benchmark, so its claims are
pinned here.

These shell out because bench.py's behaviour depends on argv and the environment.
They use tiny models and 1-2 steps; the timing numbers are meaningless at that
size, which is fine -- what is asserted is the labelling and the accounting.
"""

import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = ['--device=cpu', '--steps=1', '--warmup=0', '--batch-size=2']


def run_bench(*extra, env=None, cwd=REPO, expect_ok=True):
    result = subprocess.run(
        [sys.executable, '-m', 'optimizations.bench', *BASE, *extra],
        cwd=cwd, capture_output=True, text=True, timeout=600,
        env={**os.environ, 'PYTHONPATH': REPO, **(env or {})})
    if expect_ok:
        assert result.returncode == 0, (result.stdout + result.stderr)[-2000:]
    return result


@pytest.mark.slow
class TestBenchAccounting:
    def test_reports_shakespeare_vocab_and_params(self):
        out = run_bench().stdout
        assert 'vocab_size: 65 (dataset: shakespeare)' in out, out[-800:]
        assert 'parameters: 10,646,784' in out, out[-800:]

    def test_vocab_resolution_is_cwd_independent(self, tmp_path):
        """read_vocab_size must resolve against the repo, not the process cwd.

        Run from elsewhere, a cwd-relative lookup silently falls back to the BPE
        default of 50304 and benchmarks a ~30M-parameter model while still
        labelling the row 'shakespeare'.
        """
        out = run_bench(cwd=str(tmp_path)).stdout
        assert 'vocab_size: 65 (dataset: shakespeare)' in out, out[-800:]
        assert 'parameters: 10,646,784' in out, out[-800:]

    def test_config_file_drives_the_benchmarked_model(self):
        """The 124M config must actually benchmark 124M, not the 65-token default."""
        out = run_bench(
            '--config=' + os.path.join(REPO, 'optimizations', 'config', 'train_gpt2_124m.py'),
            '--batch-size=1', '--steps=1', '--warmup=0').stdout
        assert 'vocab_size: 50,304' in out, out[-800:]
        assert 'parameters: 123,587,328' in out, out[-800:]

    def test_single_process_never_claims_multiple_procs(self):
        """A stray WORLD_SIZE must not relabel single-process rows as 'N procs'.

        WORLD_SIZE without RANK happens inside a torchrun-spawned shell and in
        container schedulers. tokens_per_iter was already gated on real DDP, but
        the procs column, CSV field and disclosure footer were not.
        """
        out = run_bench(env={'WORLD_SIZE': '4'}).stdout
        assert 'world size    : 1' in out, out[-800:]
        assert '|     4 |' not in out, "row labelled 4 procs without real DDP"
        assert 'aggregate across ranks' not in out

    def test_baseline_is_named_in_the_output(self):
        """The speedup column is meaningless without its baseline stated."""
        out = run_bench().stdout
        assert 'baseline for the speedup column: manual / float32 / 1 proc' in out

    def test_mfu_omitted_unless_peak_flops_supplied(self):
        """An MFU against a guessed denominator is worse than no MFU."""
        out = run_bench().stdout
        assert 'MFU omitted' in out
        assert 'MFU' not in out.split('MFU omitted')[0], 'MFU column shown without --promised-flops'

    def test_mfu_reported_when_peak_flops_supplied(self):
        out = run_bench('--promised-flops=a100-bf16').stdout
        assert 'MFU omitted' not in out
        assert 'MFU' in out


@pytest.mark.slow
class TestBenchRejections:
    def test_zero_batch_size_is_rejected(self):
        """A zero batch yields zero throughput and an undefined speedup ratio."""
        r = run_bench('--batch-size=0', expect_ok=False)
        assert r.returncode != 0
        assert 'must be >= 1' in r.stdout + r.stderr

    def test_unavailable_device_degrades_instead_of_crashing(self):
        """--device=cuda on a CPU-only box must fall back, not raise."""
        r = run_bench('--device=cuda', expect_ok=False)
        combined = r.stdout + r.stderr
        if 'note: --device=cuda unavailable' in combined:
            assert r.returncode == 0, combined[-1500:]
        else:
            pytest.skip('CUDA is available here, so there is nothing to fall back from')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
