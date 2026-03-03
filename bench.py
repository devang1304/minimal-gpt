"""
Benchmark harness
=================

Measures training throughput across attention implementation, precision, and
world size, then reports every result as a ratio to one explicitly named
baseline.

    python bench.py                                   # sweep on this device
    python bench.py --config=config/train_gpt2_124m.py
    torchrun --nproc_per_node=8 bench.py              # world-size scaling

Why this file exists: a claim like "3.8x speedup" is unfalsifiable without a
stated baseline. Faster than what? Every row below names its configuration, and
the speedup column is defined against `manual attention, float32, 1 process` on
the same hardware in the same run. Numbers produced any other way should not be
published.

MFU (Model FLOPs Utilisation) is the fraction of the accelerator's peak FLOPs the
run actually achieves, so it is comparable across different hardware in a way that
tokens/sec is not. It is only reported when --promised-flops is supplied, because
an MFU against a guessed denominator is worse than no MFU at all.
"""

import argparse
import csv
import os
import sys
import time

import torch

from model import GPT, GPTConfig

# Peak dense FLOPs/s for common accelerators, for the MFU denominator
PROMISED_FLOPS = {
    'a100-bf16': 312e12, 'a100-fp32': 19.5e12,
    'h100-bf16': 989e12, 'h100-fp32': 67e12,
    '4090-bf16': 165e12, '4090-fp32': 82.6e12,
    'v100-fp16': 125e12, 'v100-fp32': 15.7e12,
}


def measure(config: GPTConfig, batch_size: int, dtype: str, device: str,
            steps: int, warmup: int, world_size: int) -> dict:
    """Run `steps` timed training iterations and return throughput metrics."""
    device_type = 'cuda' if device.startswith('cuda') else device
    torch.manual_seed(1337)

    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    if dtype == 'float32':
        ctx = torch.amp.autocast(device_type=device_type, enabled=False)
    else:
        ctx = torch.amp.autocast(device_type=device_type, dtype=getattr(torch, dtype))
    scaler = torch.amp.GradScaler(enabled=(dtype == 'float16'))

    x = torch.randint(0, config.vocab_size, (batch_size, config.block_size), device=device)
    y = torch.randint(0, config.vocab_size, (batch_size, config.block_size), device=device)

    def step():
        with ctx:
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    def sync():
        if device_type == 'cuda':
            torch.cuda.synchronize()
        elif device_type == 'mps':
            torch.mps.synchronize()

    # Warmup absorbs allocator growth and kernel autotuning, which would
    # otherwise be charged to the first measured iteration
    for _ in range(warmup):
        step()
    sync()

    if device_type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    for _ in range(steps):
        step()
    sync()
    dt = (time.time() - t0) / steps

    tokens_per_iter = batch_size * config.block_size * world_size
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9
               if device_type == 'cuda' else float('nan'))

    return {
        'ms_per_iter': dt * 1000,
        'tokens_per_sec': tokens_per_iter / dt,
        'dt': dt,
        'tokens_per_iter': tokens_per_iter,
        'peak_mem_gb': peak_gb,
        'model': model,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', help='a config/*.py to read model dims from')
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--promised-flops', default=None,
                        help=f"FLOPs/s, or one of: {', '.join(PROMISED_FLOPS)}")
    parser.add_argument('--out', default=None, help='write results to this CSV')
    args = parser.parse_args()

    # Defaults: the Shakespeare model, overridable by a config file
    settings = dict(n_layer=6, n_head=6, n_embd=384, block_size=256,
                    vocab_size=65, dropout=0.0, bias=False, batch_size=12)
    if args.config:
        exec(open(args.config).read(), settings)
    if args.batch_size:
        settings['batch_size'] = args.batch_size
    batch_size = settings['batch_size']

    promised = None
    if args.promised_flops:
        promised = PROMISED_FLOPS.get(args.promised_flops.lower())
        if promised is None:
            promised = float(args.promised_flops)

    # torchrun sets these; without it this is a single-process sweep
    ddp = int(os.environ.get('RANK', -1)) != -1
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    master = int(os.environ.get('RANK', 0)) == 0

    if torch.cuda.is_available():
        device = f'cuda:{local_rank}' if ddp else 'cuda'
        device_name = torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        device = 'mps'
        device_name = 'Apple Silicon (MPS)'
    else:
        device = 'cpu'
        device_name = 'CPU'

    # Only benchmark what the device can actually do. Claiming a bf16 or fused
    # attention result on MPS would be exactly the kind of unearned number this
    # harness exists to prevent.
    dtypes = ['float32']
    if device.startswith('cuda'):
        if torch.cuda.is_bf16_supported():
            dtypes.append('bfloat16')
        dtypes.append('float16')

    # Labelled 'sdpa', not 'flash': F.scaled_dot_product_attention is an API that
    # dispatches to one of several backends, and it selects the actual
    # FlashAttention kernel only on CUDA sm80+. On MPS and CPU it falls back to a
    # math/efficient backend. Reporting an MPS row as "Flash Attention" would be
    # precisely the unearned claim this harness exists to prevent.
    sdpa_available = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
    attentions = [('manual', False)] + ([('sdpa', True)] if sdpa_available else [])

    if master:
        print(f"device        : {device_name}")
        print(f"torch         : {torch.__version__}")
        print(f"world size    : {world_size}")
        print(f"model         : {settings['n_layer']}L/{settings['n_head']}H/"
              f"{settings['n_embd']}D block={settings['block_size']} batch={batch_size}")
        print(f"precisions    : {', '.join(dtypes)}")
        print(f"attention     : {', '.join(n for n, _ in attentions)}")
        print(f"steps         : {args.steps} timed, {args.warmup} warmup\n")

    rows = []
    for attn_name, use_flash in attentions:
        for dtype in dtypes:
            config = GPTConfig(
                n_layer=settings['n_layer'], n_head=settings['n_head'],
                n_embd=settings['n_embd'], block_size=settings['block_size'],
                vocab_size=settings['vocab_size'], dropout=settings['dropout'],
                bias=settings['bias'], use_flash=use_flash)
            try:
                r = measure(config, batch_size, dtype, device,
                            args.steps, args.warmup, world_size)
            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:  # noqa
                if master:
                    print(f"  {attn_name:6s} {dtype:9s} SKIPPED: {str(e)[:60]}")
                continue
            mfu = (r['model'].estimate_mfu(r['tokens_per_iter'], r['dt'], promised)
                   if promised else None)
            rows.append({'attention': attn_name, 'dtype': dtype,
                         'world_size': world_size, 'params': r['model'].get_num_params(),
                         'ms_per_iter': r['ms_per_iter'],
                         'tokens_per_sec': r['tokens_per_sec'],
                         'peak_mem_gb': r['peak_mem_gb'], 'mfu': mfu})
            del r
            if device.startswith('cuda'):
                torch.cuda.empty_cache()

    if not master:
        return
    if not rows:
        print("no configurations completed")
        sys.exit(1)

    # The baseline is named, not implied: manual attention at float32.
    base = next((r for r in rows if r['attention'] == 'manual'
                 and r['dtype'] == 'float32'), rows[0])
    baseline_label = f"{base['attention']} / {base['dtype']} / {base['world_size']} proc"

    header = f"| {'attention':<9} | {'dtype':<9} | {'procs':>5} | {'ms/iter':>8} " \
             f"| {'tokens/sec':>11} | {'speedup':>7} |"
    if promised:
        header += f" {'MFU':>6} |"
    if not torch.isnan(torch.tensor(base['peak_mem_gb'])):
        header += f" {'peak GB':>7} |"
    print(header)
    print('|' + '|'.join('-' * len(c) for c in header.split('|')[1:-1]) + '|')
    for r in rows:
        speedup = r['tokens_per_sec'] / base['tokens_per_sec']
        line = (f"| {r['attention']:<9} | {r['dtype']:<9} | {r['world_size']:>5} "
                f"| {r['ms_per_iter']:>8.1f} | {r['tokens_per_sec']:>11,.0f} "
                f"| {speedup:>6.2f}x |")
        if promised:
            line += f" {r['mfu'] * 100:>5.2f}% |"
        if not torch.isnan(torch.tensor(r['peak_mem_gb'])):
            line += f" {r['peak_mem_gb']:>7.2f} |"
        print(line)

    print(f"\nbaseline for the speedup column: {baseline_label} "
          f"({base['tokens_per_sec']:,.0f} tokens/sec)")
    print(f"parameters: {rows[0]['params']:,}")
    if not promised:
        print("MFU omitted: pass --promised-flops to report it against real peak FLOPs")
    if world_size == 1:
        print("world size 1: run under torchrun --nproc_per_node=N for scaling rows")

    if args.out:
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.out}")


if __name__ == '__main__':
    main()
