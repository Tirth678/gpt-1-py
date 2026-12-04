import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import math
import time

if __package__:
    from .device import device
else:
    from device import device

print(f"Using device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


def precompute_rope_freqs(head_dim, max_seq_len, base=10000.0):
    
    if head_dim <= 0 or head_dim % 2:
        raise ValueError("head_dim must be a positive even integer")
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    if base <= 0:
        raise ValueError("base must be positive")

    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):

    if x.ndim != 4:
        raise ValueError("x must have shape [batch, n_heads, seq_len, head_dim]")
    if x.shape[-1] % 2:
        raise ValueError("x's head_dim must be even")
    if cos.ndim != 2 or sin.ndim != 2 or cos.shape != sin.shape:
        raise ValueError("cos and sin must have matching 2D shapes")

    seq_len = x.shape[2]
    half_dim = x.shape[-1] // 2
    if cos.shape[0] < seq_len or cos.shape[1] != half_dim:
        raise ValueError("cos and sin tables must cover x's sequence and head dimensions")

    cos = cos[:seq_len].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)

    x1 = x[..., ::2]
    x2 = x[..., 1::2]

    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    return torch.stack([out1, out2], dim=-1).flatten(-2)


DROPOUT = 0.2

# demo_x = torch.randn(2, 4, 8)
# norm = RMSNorm(8)
# demo_out = norm(demo_x)

# print("RMSNorm demo:")
# print(f"  Input  - mean: {demo_x.mean():.3f}, std: {demo_x.std():.3f}")
# print(f"  Output - mean: {demo_out.mean():.3f}, std: {demo_out.std():.3f}")
# print(f"  Input range:  [{demo_x.min():.3f}, {demo_x.max():.3f}]")
# print(f"  Output range: [{demo_out.min():.3f}, {demo_out.max():.3f}]")
# print(f"\n  Parameters: just a scale vector of size {norm.weight.shape}")

