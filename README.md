# Minimal GPT

A from-scratch implementation of GPT for learning purposes.

## Project Structure

```
minimal-gpt/
├── model.py          # GPT model definition
├── train.py          # Training script
├── sample.py         # Text generation
├── tokenizer.py      # Character-level tokenizer
├── config/           # Training configurations
├── data/             # Dataset preparation
├── notebooks/        # Educational walkthroughs
└── tests/            # Unit tests
```

## Quick Start

```bash
# 1. Prepare data
python data/shakespeare/prepare.py

# 2. Train model
python train.py config/train_shakespeare.py

# 3. Generate text
python sample.py --out_dir=out-shakespeare
```

## Implementation Progress

- [ ] Tokenizer
- [ ] Embeddings
- [ ] Self-Attention
- [ ] MLP Block
- [ ] Transformer Block
- [ ] Full GPT Model
- [ ] Training Loop
- [ ] Generation

## Reference

Use [nanoGPT](../README.md) as a reference implementation to check your work.
