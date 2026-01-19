"""
Sampling / Text Generation
==========================

Generate text from a trained model.

Usage:
    python sample.py --out_dir=out-shakespeare
    python sample.py --out_dir=out-shakespeare --start="ROMEO:"

Reference: nanoGPT sample.py (~90 lines)
"""

import os
import pickle
from contextlib import nullcontext

import torch

from model import GPT, GPTConfig

# ============================================================================
# CONFIGURATION (override via command line)
# ============================================================================

out_dir = 'out'  # Directory containing checkpoint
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
    """
    Load a trained model and generate samples.
    
    TODO:
    1. Set random seed
    2. Load checkpoint from out_dir
    3. Reconstruct model config and create model
    4. Load model weights
    5. Set model to eval mode
    6. Load tokenizer (char-level meta.pkl or use default)
    7. Encode starting text
    8. Generate samples using model.generate()
    9. Decode and print results
    """
    
    # TODO: Set device
    # device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    # TODO: Load checkpoint
    # ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    # checkpoint = torch.load(ckpt_path, map_location=device)
    
    # TODO: Create model from checkpoint config
    # config = GPTConfig(**checkpoint['model_args'])
    # model = GPT(config)
    # model.load_state_dict(checkpoint['model'])
    # model.to(device)
    # model.eval()
    
    # TODO: Load tokenizer if available, else use simple char mapping
    # meta_path = os.path.join('data', dataset, 'meta.pkl')
    # if os.path.exists(meta_path):
    #     with open(meta_path, 'rb') as f:
    #         meta = pickle.load(f)
    #     stoi, itos = meta['stoi'], meta['itos']
    #     encode = lambda s: [stoi[c] for c in s]
    #     decode = lambda l: ''.join([itos[i] for i in l])
    
    # TODO: Encode prompt
    # if start.startswith('FILE:'):
    #     with open(start[5:], 'r') as f:
    #         start_text = f.read()
    # else:
    #     start_text = start
    # start_ids = encode(start_text)
    # x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
    
    # TODO: Generate samples
    # with torch.no_grad():
    #     for k in range(num_samples):
    #         y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
    #         print(decode(y[0].tolist()))
    #         print('---------------')
    
    raise NotImplementedError("Implement sample()")


if __name__ == "__main__":
    sample()
