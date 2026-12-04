from pathlib import Path
from urllib.request import urlretrieve

import torch

if __package__:
    from .device import device
else:
    from device import device

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "shakespeare.txt"

if not DATA_PATH.exists():
    urlretrieve(DATA_URL, DATA_PATH)

text = DATA_PATH.read_text(encoding="utf-8")

print(f"Total characters: {len(text):,}")
print(f"First 200 characters:\n{text[:200]}")


chars = sorted(set(text))
vocab_size = len(chars)


char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for i, c in enumerate(chars)}


def encode(s):
    return [char_to_idx[c] for c in s]


def decode(ids):
    return "".join(idx_to_char[i] for i in ids)


print(f"Vocabulary size: {vocab_size}")
print(f"Characters: {''.join(chars)}")
print("\nExample encoding:")
print(f"  'Hello' -> {encode('Hello')}")
print(f"  {encode('Hello')} -> '{decode(encode('Hello'))}'")

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

print(f"Training tokens:   {len(train_data):,}")
print(f"Validation tokens: {len(val_data):,}")


def get_batch(split, batch_size, context_length):
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if context_length <= 0:
        raise ValueError("context_length must be positive")

    d = train_data if split == "train" else val_data
    if context_length >= len(d):
        raise ValueError("context_length must be smaller than the selected split")

    ix = torch.randint(len(d) - context_length, (batch_size,))
    x = torch.stack([d[i:i + context_length] for i in ix])
    y = torch.stack([d[i + 1:i + context_length + 1] for i in ix])
    return x.to(device), y.to(device)


xb, yb = get_batch("train", batch_size=4, context_length=8)
# print(f"Input shape:  {xb.shape}  (batch_size x context_length)")
# print(f"Target shape: {yb.shape}")
# print("\nExample (first sequence):")
# print(f"  Input:  {decode(xb[0].tolist())!r}")
# print(f"  Target: {decode(yb[0].tolist())!r}")
# print("  (Target is input shifted by 1 character)")

__all__ = [
    "text",
    "chars",
    "vocab_size",
    "char_to_idx",
    "idx_to_char",
    "encode",
    "decode",
    "data",
    "train_data",
    "val_data",
    "get_batch",
]
