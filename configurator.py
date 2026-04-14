"""
Configurator
============

Command-line, config-file and runtime resolution. Scripts declare their settings
as plain module-level globals; this overrides them from the command line, and
resolves the two runtime facts (device, vocabulary size) that every entry point
needs and that must not be allowed to drift between them.

    python train.py config/train_shakespeare.py          # exec a config file
    python train.py config/train_shakespeare.py --max_iters=100   # then override
    python sample.py --out_dir=out-shakespeare --start="ROMEO:"

Bare arguments are Python files executed against the caller's globals. Arguments
of the form --key=value override a single global, parsed with literal_eval so
`--dropout=0.0` arrives as a float and `--top_k=None` as None.

Why not argparse? Every setting would have to be declared twice -- once as a
default and once as add_argument -- and config files would need a third
representation. This keeps one source of truth per setting, at the cost of
accepting that a config file is arbitrary Python. That trade is fine for a
research script and would not be for anything taking untrusted input.
"""

import os
import pickle
import sys
from ast import literal_eval

# Resolve data paths against the repo, not the process cwd: a cwd-relative lookup
# silently falls back to the BPE default and benchmarks/trains a different model.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def resolve_device(device: str) -> str:
    """Return `device` if usable, else the best available fallback.

    Shared rather than duplicated per script: this logic previously existed in
    three places and had already drifted, with one copy matching only the exact
    string 'cuda' and so failing to fall back for the 'cuda:N' form that DDP
    itself assigns.
    """
    if device.startswith('mps') and not _mps_available():
        return 'cuda' if _cuda_available() else 'cpu'
    if device.startswith('cuda') and not _cuda_available():
        return 'cpu'
    return device


def device_type_of(device: str) -> str:
    """Collapse 'cuda:3' to 'cuda' for the torch.amp / synchronize APIs."""
    return 'cuda' if device.startswith('cuda') else device.split(':')[0]


def _cuda_available() -> bool:
    import torch
    return torch.cuda.is_available()


def _mps_available() -> bool:
    import torch
    return torch.backends.mps.is_available()


def read_vocab_size(dataset: str, default: int = 50304) -> int:
    """Vocabulary size for `dataset`, from its meta.pkl when one exists.

    Character-level datasets ship a meta.pkl written by prepare.py; BPE datasets
    do not, and fall back to GPT-2's 50257 padded up to 50304 (a multiple of 64,
    which is friendlier to tensor cores and changes nothing semantically).
    """
    meta_path = os.path.join(_REPO_ROOT, 'data', dataset, 'meta.pkl')
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            return pickle.load(f)['vocab_size']
    return default


def resolve_data_dir(dataset: str) -> str:
    """Directory holding `dataset`'s train.bin/val.bin/meta.pkl.

    Anchored at the repo root for the same reason as read_vocab_size: a
    cwd-relative join silently resolves to a different (or missing) directory
    the moment a script isn't launched from the repo root.
    """
    return os.path.join(_REPO_ROOT, 'data', dataset)


def apply_overrides(config: dict) -> None:
    """Apply config files and --key=value overrides to `config` (pass globals())."""
    for arg in sys.argv[1:]:
        if '=' not in arg:
            assert not arg.startswith('--'), f"expected a config file, got flag {arg}"
            print(f"overriding config with {arg}:")
            with open(arg) as f:
                source = f.read()
            print(source)
            exec(source, config)  # noqa: S102 - config files are trusted local code
        else:
            assert arg.startswith('--'), f"expected --key=value, got {arg}"
            key, val = arg[2:].split('=', 1)
            if key not in config:
                raise ValueError(f"unknown config key: {key}")
            try:
                attempt = literal_eval(val)
            except (SyntaxError, ValueError):
                attempt = val  # leave bare strings alone, e.g. --device=mps
            current = config[key]
            # Type mismatches aren't validated here (config files are trusted
            # local code; see the module docstring) -- only the common
            # int-into-float case is coerced, e.g. --dropout=0 arriving as an
            # int rather than a float.
            if isinstance(current, float) and isinstance(attempt, int):
                attempt = float(attempt)
            print(f"overriding: {key} = {attempt}")
            config[key] = attempt
