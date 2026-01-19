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

Reference: nanoGPT data/shakespeare_char/prepare.py
"""

import os
import pickle
import requests
import numpy as np

# URL for Tiny Shakespeare dataset
DATA_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


def prepare():
    """
    Download and prepare the Shakespeare dataset.
    
    TODO:
    1. Download raw text if not present
    2. Read the text
    3. Get all unique characters (vocabulary)
    4. Create stoi (char to int) and itos (int to char) mappings
    5. Split into train/val (90/10)
    6. Encode train and val as integers
    7. Save as .bin files (uint16 format)
    8. Save meta.pkl with vocab info
    """
    
    # Get directory of this script
    data_dir = os.path.dirname(__file__)
    input_file = os.path.join(data_dir, 'input.txt')
    
    # TODO: Download if needed
    # if not os.path.exists(input_file):
    #     print("Downloading Shakespeare...")
    #     text = requests.get(DATA_URL).text
    #     with open(input_file, 'w', encoding='utf-8') as f:
    #         f.write(text)
    
    # TODO: Read text
    # with open(input_file, 'r', encoding='utf-8') as f:
    #     data = f.read()
    # print(f"Length of dataset: {len(data):,} characters")
    
    # TODO: Build vocabulary
    # chars = sorted(list(set(data)))
    # vocab_size = len(chars)
    # print(f"Vocabulary: {''.join(chars)}")
    # print(f"Vocab size: {vocab_size}")
    
    # TODO: Create mappings
    # stoi = {ch: i for i, ch in enumerate(chars)}
    # itos = {i: ch for i, ch in enumerate(chars)}
    
    # TODO: Encode functions
    # encode = lambda s: [stoi[c] for c in s]
    # decode = lambda l: ''.join([itos[i] for i in l])
    
    # TODO: Train/val split
    # n = len(data)
    # train_data = data[:int(n * 0.9)]
    # val_data = data[int(n * 0.9):]
    
    # TODO: Tokenize
    # train_ids = np.array(encode(train_data), dtype=np.uint16)
    # val_ids = np.array(encode(val_data), dtype=np.uint16)
    # print(f"Train tokens: {len(train_ids):,}")
    # print(f"Val tokens: {len(val_ids):,}")
    
    # TODO: Save binary files
    # train_ids.tofile(os.path.join(data_dir, 'train.bin'))
    # val_ids.tofile(os.path.join(data_dir, 'val.bin'))
    
    # TODO: Save metadata
    # meta = {
    #     'vocab_size': vocab_size,
    #     'stoi': stoi,
    #     'itos': itos,
    # }
    # with open(os.path.join(data_dir, 'meta.pkl'), 'wb') as f:
    #     pickle.dump(meta, f)
    
    # print("Done! Created train.bin, val.bin, and meta.pkl")
    
    raise NotImplementedError("Implement prepare()")


if __name__ == "__main__":
    prepare()
