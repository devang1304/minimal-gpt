"""
Configurator
============

Poor-man's argparse. Both scripts declare their settings as plain module-level
globals; this overrides them from the command line:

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

import sys
from ast import literal_eval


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
            # None is always allowed (e.g. --top_k=None); ints coerce into floats
            if attempt is not None and current is not None:
                if isinstance(current, float) and isinstance(attempt, int):
                    attempt = float(attempt)
                elif not isinstance(attempt, type(current)):
                    raise TypeError(
                        f"{key} expects {type(current).__name__}, got {val!r}")
            print(f"overriding: {key} = {attempt}")
            config[key] = attempt
