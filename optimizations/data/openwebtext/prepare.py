"""
Prepare OpenWebText
===================

Tokenize OpenWebText into flat uint16 .bin files for the 124M pretraining run.

    python optimizations/data/openwebtext/prepare.py                  # full corpus, ~54GB
    python optimizations/data/openwebtext/prepare.py --fraction=0.1   # a stated 10% subset

Full OpenWebText is ~8M documents and ~9B GPT-2 tokens, which lands around 17GB
per uint16 .bin. If you train on a subset, say which subset -- "trained on
OpenWebText" and "trained on 10% of OpenWebText" are different claims.

Tokenization uses tiktoken's GPT-2 BPE rather than our own BPETokenizer. That is
a throughput decision, not a correctness one: tokenizer.BPETokenizer is pure
Python and reproduces tiktoken's output exactly (see tests/test_bpe.py), but
tiktoken's Rust core is orders of magnitude faster and this is 9B tokens. The
from-scratch implementation demonstrates the algorithm; this uses the fast one.

Requires: pip install datasets
"""

import argparse
import os

import numpy as np
from tqdm import tqdm

NUM_PROC = max(1, (os.cpu_count() or 8) // 2)


def prepare(fraction: float = 1.0, seed: int = 1337):
    """Download, tokenize and write train.bin / val.bin."""
    import tiktoken
    from datasets import load_dataset

    data_dir = os.path.dirname(os.path.abspath(__file__))
    enc = tiktoken.get_encoding('gpt2')

    dataset = load_dataset('openwebtext', num_proc=NUM_PROC, trust_remote_code=True)

    if fraction < 1.0:
        n = int(len(dataset['train']) * fraction)
        dataset['train'] = dataset['train'].shuffle(seed=seed).select(range(n))
        print(f"using {fraction:.1%} of OpenWebText: {n:,} documents")

    # OpenWebText ships only a train split, so carve out a validation set
    split = dataset['train'].train_test_split(test_size=0.0005, seed=seed, shuffle=True)
    split['val'] = split.pop('test')

    def tokenize(example):
        # <|endoftext|> delimits documents so the model learns where text stops
        ids = enc.encode_ordinary(example['text'])
        ids.append(enc.eot_token)
        return {'ids': ids, 'len': len(ids)}

    tokenized = split.map(tokenize, remove_columns=['text'], num_proc=NUM_PROC,
                          desc="tokenizing")

    for name, dset in tokenized.items():
        total = int(np.sum(dset['len'], dtype=np.uint64))
        path = os.path.join(data_dir, f'{name}.bin')
        # Write through a memmap: the corpus is far larger than RAM, and the
        # training loop reads it back the same way.
        arr = np.memmap(path, dtype=np.uint16, mode='w+', shape=(total,))
        idx = 0
        # Shard to keep each to_numpy() batch small enough to hold in memory, but
        # never into more shards than there are documents: the val split of a
        # --fraction subset can be far smaller than 1024 docs, and an empty shard
        # makes np.concatenate raise "need at least one array to concatenate"
        # after the whole tokenization pass has already been paid for.
        num_shards = max(1, min(1024, len(dset)))
        for shard in tqdm(range(num_shards), desc=f"writing {name}.bin"):
            batch = dset.shard(num_shards=num_shards, index=shard, contiguous=True) \
                        .with_format('numpy')
            if len(batch) == 0:
                continue
            written = np.concatenate(batch['ids'])
            # Cast explicitly: slice-assigning int64 into a uint16 memmap uses
            # numpy's unsafe rule and would silently wrap ids >= 65536 (reachable
            # only with a larger-vocab encoding than gpt2, but silent if so).
            if written.max() > np.iinfo(np.uint16).max:
                raise ValueError(
                    f"token id {written.max()} exceeds uint16; this .bin format "
                    f"cannot represent vocabularies above 65535")
            arr[idx:idx + len(written)] = written.astype(np.uint16)
            idx += len(written)
        arr.flush()
        print(f"{name}.bin: {total:,} tokens ({total * 2 / 1e9:.2f} GB)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='fraction of OpenWebText to use (default: all)')
    parser.add_argument('--seed', type=int, default=1337)
    args = parser.parse_args()
    prepare(fraction=args.fraction, seed=args.seed)
