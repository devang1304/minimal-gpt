"""
Sampling / Text Generation
==========================

Generate text from a trained model.

Usage:
    python sample.py --out_dir=out-shakespeare
    python sample.py --out_dir=out-shakespeare --start="ROMEO:"
    python sample.py --out_dir=out-shakespeare --start="FILE:prompt.txt"

Sampling knobs worth understanding:
- temperature divides the logits before softmax. Below 1 sharpens the
  distribution (safer, more repetitive); above 1 flattens it (more surprising,
  more misspellings). At 0 it would be pure argmax.
- top_k truncates to the k most likely tokens before sampling, which removes the
  long tail of near-zero-probability nonsense that temperature alone leaves in.
"""

import os
import pickle

import torch

from configurator import apply_overrides, resolve_data_dir, resolve_device
from model import GPT, GPTConfig

# ============================================================================
# CONFIGURATION (override via command line)
# ============================================================================

out_dir = 'out'  # Directory containing checkpoint
# Which data/<dataset>/meta.pkl holds the vocabulary. None means "use whatever
# the checkpoint says it was trained on", which is almost always what you want;
# set it explicitly only to decode with a different vocabulary on purpose.
dataset = None
start = "\n"  # Starting text for generation (or "FILE:prompt.txt")
num_samples = 3  # Number of samples to generate
max_new_tokens = 200  # Tokens to generate per sample
temperature = 0.8  # 1.0 = no change, <1.0 = more deterministic, >1.0 = more random
top_k = 200  # Only sample from top k tokens (None = no filtering)
seed = 1337
device = 'mps'  # 'cpu', 'cuda', or 'mps'


# ============================================================================
# MAIN SAMPLING FUNCTION
# ============================================================================

def sample():
    """Load a trained model and generate samples."""
    global device

    torch.manual_seed(seed)
    device = resolve_device(device)

    # Rebuild the architecture from the checkpoint's own model_args rather than
    # from this file's globals, so sampling can never silently disagree with how
    # the weights were trained.
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    # Filter to GPTConfig's actual fields and drop non-persistent buffer keys:
    # the checkpoint format is allowed to evolve (e.g. a field or a buffer's
    # persistence can be dropped from model.py) without making every
    # previously-saved checkpoint permanently unloadable.
    known_fields = GPTConfig.__dataclass_fields__.keys()
    model_args = {k: v for k, v in checkpoint['model_args'].items() if k in known_fields}
    model = GPT(GPTConfig(**model_args))
    state = {k: v for k, v in checkpoint['model'].items() if not k.endswith('.mask')}
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    # Prefer this checkpoint's own val_loss; fall back to best_val_loss for
    # checkpoints written before the two were distinguished.
    reported = checkpoint.get('val_loss', checkpoint.get('best_val_loss', float('nan')))
    print(f"loaded {ckpt_path} | iter {checkpoint.get('iter_num', '?')} | "
          f"val loss {reported:.4f} | {model.get_num_params():,} params")

    # The vocabulary must be the exact one used in training -- a different
    # char->int mapping would decode fluent output into noise. The checkpoint
    # records the dataset it trained on, so honour that unless overridden;
    # defaulting to 'shakespeare' would silently decode a BPE model with a
    # 65-entry character vocabulary.
    resolved_dataset = dataset or checkpoint.get('config', {}).get('dataset', 'shakespeare')
    meta_path = os.path.join(resolve_data_dir(resolved_dataset), 'meta.pkl')
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        stoi, itos = meta['stoi'], meta['itos']
        encode = lambda s: [stoi[c] for c in s]  # noqa: E731
        decode = lambda ids: ''.join(itos[i] for i in ids)  # noqa: E731
    else:
        import tiktoken
        enc = tiktoken.get_encoding('gpt2')
        encode = lambda s: enc.encode(s, allowed_special={'<|endoftext|>'})  # noqa: E731
        decode = enc.decode

    if start.startswith('FILE:'):
        with open(start[5:], 'r', encoding='utf-8') as f:
            start_text = f.read()
    else:
        start_text = start
    x = torch.tensor(encode(start_text), dtype=torch.long, device=device)[None, ...]

    for _ in range(num_samples):
        y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
        print(decode(y[0].tolist()))
        print('---------------')


if __name__ == "__main__":
    apply_overrides(globals())
    sample()
