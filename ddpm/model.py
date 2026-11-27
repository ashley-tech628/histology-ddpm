import math

import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalEmbedding(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.width = width

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.width // 2
        frequencies = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / max(half - 1, 1)
        )
        phase = t.float()[:, None] * frequencies[None]
        return torch.cat((phase.sin(), phase.cos()), dim=1)


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return (h + self.skip(x)) / math.sqrt(2)


class Attention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, 4, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        seq = self.norm(x).flatten(2).transpose(1, 2)
        seq, _ = self.attn(seq, seq, seq, need_weights=False)
        return (x + seq.transpose(1, 2).reshape(b, c, h, w)) / math.sqrt(2)


class UNet(nn.Module):
    def __init__(self, base_channels: int = 64):
        super().__init__()
        assert base_channels % 8 == 0
        time_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(base_channels), nn.Linear(base_channels, time_dim),
            nn.SiLU(), nn.Linear(time_dim, time_dim),
        )
        widths = [base_channels, base_channels * 2, base_channels * 4]
        self.stem = nn.Conv2d(3, widths[0], 3, padding=1)
        self.down_blocks = nn.ModuleList()
        self.downsample = nn.ModuleList()
        previous = widths[0]
        for width in widths:
            self.down_blocks.append(ResBlock(previous, width, time_dim))
            self.downsample.append(nn.Conv2d(width, width, 3, stride=2, padding=1))
            previous = width
        self.middle1 = ResBlock(previous, previous, time_dim)
        self.attention = Attention(previous)
        self.middle2 = ResBlock(previous, previous, time_dim)
        self.upsample = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for width in reversed(widths):
            self.upsample.append(nn.Conv2d(previous, previous, 3, padding=1))
            self.up_blocks.append(ResBlock(previous + width, width, time_dim))
            previous = width
        self.final_norm = nn.GroupNorm(8, previous)
        self.final = nn.Conv2d(previous, 3, 3, padding=1)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.time_mlp(t)
        x = self.stem(x)
        skips = []
        for block, down in zip(self.down_blocks, self.downsample):
            x = block(x, emb)
            skips.append(x)
            x = down(x)
        x = self.middle2(self.attention(self.middle1(x, emb)), emb)
        for up, block in zip(self.upsample, self.up_blocks):
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = block(torch.cat((up(x), skip), dim=1), emb)
        return self.final(F.silu(self.final_norm(x)))
