"""Attention U-Net baseline for the 91x129 MERRA-2 forecasting task.

This is deliberately a different architecture family from FNO: a convolutional
encoder-decoder with skip connections and a bottleneck self-attention block.
It receives the same 54-channel state, 8-dimensional context, and two
coordinates as the FNO/SC-SIB baselines, uses the same residual forecast head,
and is trained with the same data and step budget.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = 8 if channels % 8 == 0 else 4
    return nn.GroupNorm(groups, channels)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            _group_norm(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            _group_norm(out_channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class AttentionUNet(nn.Module):
    def __init__(
        self,
        channels: int = 54,
        width: int = 64,
        depth: int = 4,
        context_dim: int = 8,
        use_context_in_lift: bool = True,
        use_residual: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_context_in_lift = bool(use_context_in_lift)
        self.use_residual = bool(use_residual)
        self.depth = int(depth)
        lift_channels = channels + 2 + (context_dim if use_context_in_lift else 0)

        self.stem = ConvBlock(lift_channels, width)
        self.encoder = nn.ModuleList()
        self.pools = nn.ModuleList()
        current = width
        for level in range(self.depth):
            out_channels = width * (2 ** level)
            self.encoder.append(ConvBlock(current, out_channels))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            current = out_channels

        self.bottleneck = ConvBlock(current, current * 2)
        bottleneck_channels = current * 2
        self.attention_norm_1 = nn.LayerNorm(bottleneck_channels)
        self.attention = nn.MultiheadAttention(
            bottleneck_channels,
            num_heads=8,
            dropout=float(dropout),
            batch_first=True,
        )
        self.attention_norm_2 = nn.LayerNorm(bottleneck_channels)
        self.attention_mlp = nn.Sequential(
            nn.Linear(bottleneck_channels, bottleneck_channels * 2),
            nn.GELU(),
            nn.Linear(bottleneck_channels * 2, bottleneck_channels),
        )

        self.decoder = nn.ModuleList()
        current = bottleneck_channels
        for level in reversed(range(self.depth)):
            skip_channels = width * (2 ** level)
            out_channels = skip_channels
            self.decoder.append(ConvBlock(current + skip_channels, out_channels))
            current = out_channels

        self.head = nn.Sequential(
            nn.Conv2d(width, width * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width * 2, channels, kernel_size=1),
        )

    def _attention(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        normed = self.attention_norm_1(tokens)
        attended, _ = self.attention(normed, normed, normed, need_weights=False)
        tokens = tokens + attended
        tokens = tokens + self.attention_mlp(self.attention_norm_2(tokens))
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        sample_gates: bool | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        y_coord = torch.linspace(
            -1.0, 1.0, x.shape[-2], device=x.device, dtype=x.dtype
        )
        x_coord = torch.linspace(
            -1.0, 1.0, x.shape[-1], device=x.device, dtype=x.dtype
        )
        yy, xx = torch.meshgrid(y_coord, x_coord, indexing="ij")
        coordinates = torch.stack([yy, xx], dim=0)[None].expand(
            x.shape[0], -1, -1, -1
        )
        lift_inputs = [x, coordinates]
        if self.use_context_in_lift:
            context_map = context[:, :, None, None].expand(
                -1, -1, x.shape[-2], x.shape[-1]
            )
            lift_inputs.insert(1, context_map)
        hidden = self.stem(torch.cat(lift_inputs, dim=1))

        skips: list[Tensor] = []
        for block, pool in zip(self.encoder, self.pools):
            hidden = block(hidden)
            skips.append(hidden)
            hidden = pool(hidden)

        hidden = self._attention(self.bottleneck(hidden))
        for block, skip in zip(self.decoder, reversed(skips)):
            hidden = F.interpolate(
                hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            hidden = block(torch.cat([hidden, skip], dim=1))

        prediction = self.head(hidden)
        if self.use_residual:
            prediction = x + prediction
        zero = x.new_zeros(())
        return prediction, {
            "kl": zero,
            "retention": x.new_ones(()),
            "entropy": zero,
        }
