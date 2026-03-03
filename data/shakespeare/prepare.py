"""
Prepare Shakespeare Dataset
===========================

Download and preprocess the Tiny Shakespeare dataset for training.

What this script does:
1. Download the raw text file (~1MB)
2. Build character-level tokenizer
3. Split into train/val (90/10)
4. Save as binary files (train.bin, val.bin)
5. Save tokenizer metadata (meta.pkl)

Output files:
- data/shakespeare/input.txt  (raw text)
- data/shakespeare/train.bin  (tokenized training data)
- data/shakespeare/val.bin    (tokenized validation data)
- data/shakespeare/meta.pkl   (tokenizer: stoi, itos, vocab_size)

Why flat .bin files rather than a pickled array? train.py memory-maps these, so
it reads batches straight from disk without loading the corpus into RAM. That
matters not at all for 1MB of Shakespeare and entirely for OpenWebText.
"""

import os
import pickle
import sys

import numpy as np
import requests

# Import the tokenizer from the repo root rather than re-deriving the vocabulary
# here. Two copies of the char->int mapping is how train.bin and meta.pkl drift
# out of sync.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tokenizer import CharacterTokenizer  # noqa: E402

# URL for Tiny Shakespeare dataset
DATA_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


def prepare():
    """Download and prepare the Shakespeare dataset."""

    # Get directory of this script
    data_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(data_dir, 'input.txt')

    if not os.path.exists(input_file):
        print("Downloading Shakespeare...")
        with open(input_file, 'w', encoding='utf-8') as f:
            f.write(requests.get(DATA_URL, timeout=30).text)

    with open(input_file, 'r', encoding='utf-8') as f:
        data = f.read()
    print(f"Length of dataset: {len(data):,} characters")

    # Vocabulary comes from the full corpus, so a character appearing only in the
    # validation split still has an id and never triggers a KeyError at eval time.
    tokenizer = CharacterTokenizer()
    tokenizer.build_vocab(data)
    print(f"Vocabulary: {''.join(tokenizer.stoi.keys())!r}")
    print(f"Vocab size: {tokenizer.vocab_size}")

    n = len(data)
    train_data = data[:int(n * 0.9)]
    val_data = data[int(n * 0.9):]

    # uint16 is enough for any vocab under 65,536 and halves the file size
    # versus int32. train.py casts to int64 on load, which nn.Embedding requires.
    train_ids = np.array(tokenizer.encode(train_data), dtype=np.uint16)
    val_ids = np.array(tokenizer.encode(val_data), dtype=np.uint16)
    print(f"Train tokens: {len(train_ids):,}")
    print(f"Val tokens: {len(val_ids):,}")

    train_ids.tofile(os.path.join(data_dir, 'train.bin'))
    val_ids.tofile(os.path.join(data_dir, 'val.bin'))

    # sample.py reads this to reconstruct the exact vocabulary used in training
    meta = {
        'vocab_size': tokenizer.vocab_size,
        'stoi': tokenizer.stoi,
        'itos': tokenizer.itos,
    }
    with open(os.path.join(data_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)

    print("Done! Created train.bin, val.bin, and meta.pkl")


if __name__ == "__main__":
    prepare()
