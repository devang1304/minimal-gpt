"""
Optimizations: benchmark harness
=================================

Measures training throughput across attention implementation, precision, and
world size, then reports every result as a ratio to one explicitly named
baseline: the barebones model.py, unmodified.

    python -m optimizations.bench                                   # sweep on this device
    python -m optimizations.bench --config=optimizations/config/train_gpt2_124m.py
    torchrun --nproc_per_node=8 -m optimizations.bench              # world-size scaling

Why this file exists: a claim like "3.8x speedup" is unfalsifiable without a
stated baseline. Faster than what? Every row below names its configuration, and
the speedup column is defined against `manual attention, float32, 1 process` --
the barebones model.py, built with no optimizations.model import at all -- on
the same hardware in the same run. Numbers produced any other way should not be
published.

MFU (Model FLOPs Utilisation) is the fraction of the accelerator's peak FLOPs the
run actually achieves, so it is comparable across different hardware in a way that
tokens/sec is not. It is only reported when --promised-flops is supplied, because
an MFU against a guessed denominator is worse than no MFU at all.
"""

import argparse
import csv
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configurator import device_type_of, read_vocab_size, resolve_device  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402
from optimizations.model import estimate_mfu, make_fast  # noqa: E402

# Peak dense FLOPs/s for common accelerators, for the MFU denominator
PROMISED_FLOPS = {
    'a100-bf16': 312e12, 'a100-fp32': 19.5e12,
    'h100-bf16': 989e12, 'h100-fp32': 67e12,
    '4090-bf16': 165e12, '4090-fp32': 82.6e12,
    'v100-fp16': 125e12, 'v100-fp32': 15.7e12,
}


def measure(config: GPTConfig, batch_size: int, dtype: str, device: str,
            steps: int, warmup: int, world_size: int, use_flash: bool = False,
            ddp: bool = False, local_rank: int = 0, weight_decay: float = 1e-1,
            grad_clip: float = 1.0) -> dict:
    """Run `steps` timed training iterations and return throughput metrics.

    `use_flash` swaps the model to the fused kernel via make_fast() AFTER
    construction -- the comparison point is the barebones GPT with one thing
    changed, not a second implementation. When `ddp` is set the model is also
    wrapped in DistributedDataParallel, so the timed step includes the gradient
    all-reduce: that is what makes multiplying throughput by world_size
    legitimate, since N unsynchronized processes would report N times the
    throughput while doing none of the work real data-parallel training pays for.
    """
    device_type = device_type_of(device)
    torch.manual_seed(1337)

    raw_model = GPT(config).to(device)
    if use_flash:
        make_fast(raw_model)

    # Mirror train.py's optimizer exactly (decay 2D weights only), or the
    # benchmark measures a cheaper step than training actually performs.
    decay = [p for p in raw_model.parameters() if p.dim() >= 2]
    no_decay = [p for p in raw_model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ], lr=1e-4, betas=(0.9, 0.95))

    model = raw_model
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(raw_model,
                    device_ids=[local_rank] if device_type == 'cuda' else None)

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
        if grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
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

    # world_size is only folded in when the ranks were actually synchronised
    # above; otherwise this reports honest single-process throughput.
    tokens_per_iter = batch_size * config.block_size * (world_size if ddp else 1)
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9
               if device_type == 'cuda' else float('nan'))

    return {
        'ms_per_iter': dt * 1000,
        'tokens_per_sec': tokens_per_iter / dt,
        'dt': dt,
        'tokens_per_iter': tokens_per_iter,
        'peak_mem_gb': peak_gb,
        'params': raw_model.get_num_params(),
        'model': raw_model,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', help='an optimizations/config/*.py to read model dims from')
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--promised-flops', default=None,
                        help=f"FLOPs/s, or one of: {', '.join(PROMISED_FLOPS)}")
    parser.add_argument('--out', default=None, help='write results to this CSV')
    parser.add_argument('--device', default=None,
                        help="force a device ('cpu', 'mps', 'cuda'); "
                             "default is the best available")
    args = parser.parse_args()

    # Defaults: the Shakespeare model, overridable by a config file. vocab_size
    # starts as None and is resolved from the dataset the same way train.py does
    # it -- config files deliberately omit vocab_size, so a hardcoded default
    # here would silently benchmark a 65-token model for a BPE config.
    settings = dict(n_layer=6, n_head=6, n_embd=384, block_size=256,
                    vocab_size=None, dataset='shakespeare', dropout=0.0,
                    bias=False, batch_size=12, weight_decay=1e-1, grad_clip=1.0)
    if args.config:
        exec(open(args.config).read(), settings)
    if settings['vocab_size'] is None:
        settings['vocab_size'] = read_vocab_size(settings['dataset'])
    if args.batch_size is not None:   # not `if args.batch_size:` -- 0 is explicit
        settings['batch_size'] = args.batch_size
    batch_size = settings['batch_size']
    if batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {batch_size} "
                     f"(a zero batch yields zero throughput and no speedup ratio)")

    promised = None
    if args.promised_flops:
        promised = PROMISED_FLOPS.get(args.promised_flops.lower())
        if promised is None:
            promised = float(args.promised_flops)

    # torchrun sets these; without it this is a single-process sweep
    ddp = int(os.environ.get('RANK', -1)) != -1
    # Only trust WORLD_SIZE when RANK proves we are actually one of N launched
    # ranks. A stray WORLD_SIZE in the environment (a torchrun-spawned shell, a
    # k8s pod) would otherwise label single-process rows as 'N procs'.
    world_size = int(os.environ.get('WORLD_SIZE', 1)) if ddp else 1
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    master = int(os.environ.get('RANK', 0)) == 0
    if ddp:
        # Real process group, so the timed step below pays the all-reduce cost
        # that a multi-GPU throughput number is supposed to include.
        from torch.distributed import destroy_process_group, init_process_group
        init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo')

    if args.device:
        # Through resolve_device like every other entry point, so --device=cuda on
        # a CPU-only box degrades instead of dying in get_device_name().
        device = resolve_device(args.device)
        if device == 'cuda' and ddp:
            device = f'cuda:{local_rank}'
        device_name = (torch.cuda.get_device_name(0)
                       if device.startswith('cuda') else device)
        if device != args.device:
            print(f"note: --device={args.device} unavailable, using {device}")
    elif torch.cuda.is_available():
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

    def agree(ok: bool) -> bool:
        """Reduce a per-rank ok/failed flag to a decision every rank shares.

        Skipping a configuration must be collective. If one rank OOMs on `manual`
        (which materialises a BxHxTxT score matrix) while another does not, a
        unilateral `continue` leaves the ranks on different configurations: they
        all-reduce mismatched work into a fabricated row and then deadlock in the
        next DDP constructor.
        """
        if not ddp:
            return ok
        from torch.distributed import ReduceOp, all_reduce
        flag = torch.tensor([1.0 if ok else 0.0], device=device)
        all_reduce(flag, op=ReduceOp.MIN)
        return bool(flag.item())

    rows = []
    aborted = False
    for attn_name, use_flash in attentions:
        if aborted:
            break
        for dtype in dtypes:
            config = GPTConfig(
                n_layer=settings['n_layer'], n_head=settings['n_head'],
                n_embd=settings['n_embd'], block_size=settings['block_size'],
                vocab_size=settings['vocab_size'], dropout=settings['dropout'],
                bias=settings['bias'])

            # Probe without DDP first, so an OOM is detected before any collective
            # op has been issued for this configuration and the skip stays in sync.
            probe_ok = True
            if ddp:
                try:
                    measure(config, batch_size, dtype, device, steps=1, warmup=0,
                            world_size=1, use_flash=use_flash, ddp=False,
                            weight_decay=settings['weight_decay'],
                            grad_clip=settings['grad_clip'])
                except (RuntimeError, torch.cuda.OutOfMemoryError):  # noqa
                    probe_ok = False
                if device.startswith('cuda'):
                    torch.cuda.empty_cache()
            if not agree(probe_ok):
                if master:
                    print(f"  {attn_name:6s} {dtype:9s} SKIPPED: "
                          f"failed to fit on at least one rank")
                continue

            try:
                r = measure(config, batch_size, dtype, device,
                            args.steps, args.warmup, world_size, use_flash=use_flash,
                            ddp=ddp, local_rank=local_rank,
                            weight_decay=settings['weight_decay'],
                            grad_clip=settings['grad_clip'])
                run_ok = True
            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:  # noqa
                run_ok, err = False, str(e)[:60]
            if not agree(run_ok):
                # A failure after DDP was constructed may have left the group
                # mid-collective; continuing risks a hang, so stop the sweep and
                # report what was already measured.
                if master:
                    print(f"  {attn_name:6s} {dtype:9s} FAILED after sync"
                          f"{': ' + err if not run_ok else ''} -- aborting sweep")
                aborted = True
                break
            mfu = (estimate_mfu(r['model'], r['tokens_per_iter'], r['dt'], promised)
                   if promised else None)
            rows.append({'attention': attn_name, 'dtype': dtype,
                         'world_size': world_size, 'params': r['params'],
                         'ms_per_iter': r['ms_per_iter'],
                         'tokens_per_sec': r['tokens_per_sec'],
                         'peak_mem_gb': r['peak_mem_gb'], 'mfu': mfu})
            del r
            if device.startswith('cuda'):
                torch.cuda.empty_cache()

    if ddp:
        destroy_process_group()
    if not master:
        return
    if not rows:
        print("no configurations completed")
        sys.exit(1)

    # The baseline is named, not implied: manual attention at float32.
    base = next((r for r in rows if r['attention'] == 'manual'
                 and r['dtype'] == 'float32'), rows[0])
    baseline_label = f"{base['attention']} / {base['dtype']} / {base['world_size']} proc"

    # Constant for the whole sweep: peak memory is only tracked on CUDA.
    has_mem = not math.isnan(base['peak_mem_gb'])

    header = f"| {'attention':<9} | {'dtype':<9} | {'procs':>5} | {'ms/iter':>8} " \
             f"| {'tokens/sec':>11} | {'speedup':>7} |"
    if promised:
        header += f" {'MFU':>6} |"
    if has_mem:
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
        if has_mem:
            line += f" {r['peak_mem_gb']:>7.2f} |"
        print(line)

    print(f"\nbaseline for the speedup column: {baseline_label} "
          f"({base['tokens_per_sec']:,.0f} tokens/sec)")
    print(f"parameters: {rows[0]['params']:,}")
    print(f"vocab_size: {settings['vocab_size']:,} (dataset: {settings['dataset']})")
    if not promised:
        print("MFU omitted: pass --promised-flops to report it against real peak FLOPs")
    if world_size == 1:
        print("world size 1: run under torchrun --nproc_per_node=N for scaling rows")
    elif ddp:
        print(f"world size {world_size}: throughput is aggregate across ranks, "
              f"measured with DDP gradient all-reduce in the timed step")

    if args.out:
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.out}")


if __name__ == '__main__':
    main()
