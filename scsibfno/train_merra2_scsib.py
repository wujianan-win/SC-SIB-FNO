"""Memory-streamed MERRA-2 training for a stochastic SC-SIB Fourier operator.

Raw NASA granules are opened remotely and each day is held in memory only.  The
only local outputs are model checkpoints, metrics and a run configuration.

The model keeps the manuscript's actual innovation:

* a context-only spectral prior built from calendar and low-frequency aerosol
  summaries that are available before the forecast target;
* an input-dependent stochastic posterior over Fourier coefficients;
* a scalar bisection threshold that enforces the exact expected gate budget;
* a conditional Bernoulli KL penalty between posterior and context prior.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .merra2_stream import MERRA2OnDemand


SEED = 20261123
CHANNEL_COUNT = 54
CONTEXT_DIM = 8
MODEL_VARIANTS = (
    "scsib",
    "scsib_no_context_prior",
    "deterministic_topk",
    "fno",
)
DUST_CHANNELS = (3, 8)  # DUEXTTAU and DUSMASS


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def transform_fields(values: np.ndarray) -> np.ndarray:
    """Apply fixed physical scaling without a preliminary statistics pass."""
    x = np.asarray(values, dtype=np.float32).copy()
    if x.shape[-3] != CHANNEL_COUNT:
        raise ValueError(f"expected 54 channels, received {x.shape[-3]}")

    # Seven optical depths, followed by five surface mass concentrations.
    x[..., 0:7, :, :] = np.log1p(np.maximum(x[..., 0:7, :, :], 0.0) * 10.0)
    x[..., 7:12, :, :] = np.log1p(
        np.maximum(x[..., 7:12, :, :], 0.0) * 1.0e9
    )

    # Surface Q, T, U, V, SLP and precipitation.
    x[..., 12, :, :] *= 1.0e3
    x[..., 13, :, :] = (x[..., 13, :, :] - 273.15) / 20.0
    x[..., 14:16, :, :] /= 20.0
    x[..., 16, :, :] = (x[..., 16, :, :] - 101325.0) / 10000.0
    x[..., 17, :, :] = np.log1p(
        np.maximum(x[..., 17, :, :], 0.0) * 86400.0
    )

    # Four upper-air variables, each stored at nine model levels.
    x[..., 18:27, :, :] *= 1.0e3
    x[..., 27:36, :, :] = (x[..., 27:36, :, :] - 250.0) / 30.0
    x[..., 36:54, :, :] /= 30.0
    return np.nan_to_num(x, nan=0.0, posinf=20.0, neginf=-20.0)


def context_features(x: Tensor, target_times: Sequence[np.datetime64]) -> Tensor:
    """Context available before Y: time metadata and coarse dust summaries."""
    rows: list[list[float]] = []
    for value in target_times:
        stamp = np.datetime64(value, "s").astype(datetime)
        day_phase = 2.0 * math.pi * (stamp.timetuple().tm_yday - 1) / 366.0
        hour_phase = 2.0 * math.pi * stamp.hour / 24.0
        rows.append(
            [
                math.sin(day_phase),
                math.cos(day_phase),
                math.sin(hour_phase),
                math.cos(hour_phase),
            ]
        )
    calendar = torch.tensor(rows, device=x.device, dtype=x.dtype)
    duaod = x[:, 3]
    dusmc = x[:, 8]
    summaries = torch.stack(
        [
            duaod.mean(dim=(-2, -1)),
            duaod.std(dim=(-2, -1)),
            dusmc.mean(dim=(-2, -1)),
            dusmc.std(dim=(-2, -1)),
        ],
        dim=-1,
    )
    return torch.cat([calendar, summaries], dim=-1)


def exact_budget_probabilities(
    score: Tensor,
    budget_ratio: float,
    temperature: float,
    iterations: int = 36,
) -> Tensor:
    """Bernoulli probabilities whose mean equals ``budget_ratio`` per sample."""
    if not 0.0 < budget_ratio <= 1.0:
        raise ValueError("budget_ratio must be in (0, 1]")
    tau = max(float(temperature), 1.0e-4)
    flat = score.flatten(1)
    with torch.no_grad():
        detached = flat.detach()
        lo = detached.min(dim=1).values - 30.0 * tau
        hi = detached.max(dim=1).values + 30.0 * tau
        for _ in range(iterations):
            threshold = 0.5 * (lo + hi)
            mean = torch.sigmoid((detached - threshold[:, None]) / tau).mean(1)
            lo = torch.where(mean > budget_ratio, threshold, lo)
            hi = torch.where(mean > budget_ratio, hi, threshold)
        threshold = 0.5 * (lo + hi)
    return torch.sigmoid((flat - threshold[:, None]) / tau).reshape_as(score)


def bernoulli_kl(q: Tensor, p: Tensor) -> Tensor:
    eps = torch.finfo(q.dtype).eps
    q = q.clamp(eps, 1.0 - eps)
    p = p.clamp(eps, 1.0 - eps)
    return (q * (q / p).log() + (1.0 - q) * ((1.0 - q) / (1.0 - p)).log()).mean()


def spectral_amplitude_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Relative Fourier-amplitude error used beside the grid-space loss."""
    predicted_spectrum = torch.fft.rfft2(prediction, norm="ortho").abs()
    target_spectrum = torch.fft.rfft2(target, norm="ortho").abs()
    numerator = (predicted_spectrum - target_spectrum).square().mean()
    denominator = target_spectrum.square().mean().clamp_min(1.0e-6)
    return numerator / denominator


def latitude_channel_weighted_mse(
    prediction: Tensor,
    target: Tensor,
    dust_weight: float = 2.0,
    south: float = 15.0,
    north: float = 60.0,
) -> Tensor:
    """Area-weighted MSE with an explicit, auditable dust-task emphasis.

    The latitude weights correct the unequal physical area represented by the
    regular latitude-longitude grid.  ``dust_weight`` is intentionally exposed
    as a sensitivity parameter rather than hidden inside preprocessing.
    """
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("prediction and target must share [B,C,H,W] shape")
    if dust_weight <= 0:
        raise ValueError("dust_weight must be positive")
    latitudes = torch.linspace(
        south, north, prediction.shape[-2], device=prediction.device,
        dtype=prediction.dtype,
    )
    area = torch.cos(torch.deg2rad(latitudes)).clamp_min(1.0e-6)
    area = area / area.mean()
    channels = torch.ones(
        prediction.shape[1], device=prediction.device, dtype=prediction.dtype
    )
    channels[list(DUST_CHANNELS)] = dust_weight
    channels = channels / channels.mean()
    weights = channels[None, :, None, None] * area[None, None, :, None]
    return ((prediction - target).square() * weights).mean()


def latitude_weighted_dust_mse(
    prediction: Tensor,
    target: Tensor,
    south: float = 15.0,
    north: float = 60.0,
) -> Tensor:
    """Latitude-area-weighted MSE for DUEXTTAU and DUSMASS only."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("prediction and target must share [B,C,H,W] shape")
    if prediction.shape[1] <= max(DUST_CHANNELS):
        raise ValueError("prediction does not contain the configured dust channels")
    latitudes = torch.linspace(
        south,
        north,
        prediction.shape[-2],
        device=prediction.device,
        dtype=prediction.dtype,
    )
    area = torch.cos(torch.deg2rad(latitudes)).clamp_min(1.0e-6)
    area = area / area.mean()
    dust_prediction = prediction[:, list(DUST_CHANNELS)]
    dust_target = target[:, list(DUST_CHANNELS)]
    return (
        (dust_prediction - dust_target).square()
        * area[None, None, :, None]
    ).mean()


def v11_dust_aware_combined_mse(
    prediction: Tensor,
    target: Tensor,
    dust_mix: float = 0.20,
) -> tuple[Tensor, Tensor, Tensor]:
    """Convex V1/global and dust-specialist objective used by V1.1.

    ``dust_mix=0`` is exactly the V1 grid-space MSE.  Keeping the original
    objective as an explicit component avoids the V2 failure mode where the
    global target was silently replaced by a differently weighted target.
    """
    if not 0.0 <= dust_mix <= 1.0:
        raise ValueError("dust_mix must be in [0, 1]")
    global_mse = F.mse_loss(prediction, target)
    dust_mse = latitude_weighted_dust_mse(prediction, target)
    combined = (1.0 - dust_mix) * global_mse + dust_mix * dust_mse
    return combined, global_mse, dust_mse


class SCSIBSpectralConv2d(nn.Module):
    def __init__(
        self,
        width: int,
        modes_y: int,
        modes_x: int,
        context_dim: int,
        context_rank: int,
        budget_ratio: float,
        temperature: float,
        use_context_prior: bool = True,
        gate_mode: str = "stochastic",
        standardize_gate_logits: bool = False,
        use_energy_update: bool = True,
    ) -> None:
        super().__init__()
        self.width = width
        self.modes_y = modes_y
        self.modes_x = modes_x
        self.context_rank = context_rank
        self.budget_ratio = budget_ratio
        self.temperature = temperature
        self.use_context_prior = use_context_prior
        if gate_mode not in (
            "stochastic",
            "deterministic_topk",
            "deterministic_topk_ste",
            "soft_expected",
            "all",
        ):
            raise ValueError(f"unknown gate_mode: {gate_mode}")
        self.gate_mode = gate_mode
        self.standardize_gate_logits = bool(standardize_gate_logits)
        self.use_energy_update = bool(use_energy_update)
        scale = 1.0 / max(width, 1)
        shape = (width, width, 2 * modes_y, modes_x)
        self.weight_real = nn.Parameter(scale * torch.randn(shape))
        self.weight_imag = nn.Parameter(scale * torch.randn(shape))
        self.base_prior = nn.Parameter(torch.zeros(width, 2 * modes_y, modes_x))
        self.context_basis = nn.Parameter(
            0.02 * torch.randn(context_rank, width, 2 * modes_y, modes_x)
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, 32),
            nn.GELU(),
            nn.Linear(32, context_rank),
        )
        self.energy_scale = nn.Parameter(torch.tensor(0.7))
        if not use_context_prior:
            self.context_basis.requires_grad_(False)
            for parameter in self.context_encoder.parameters():
                parameter.requires_grad_(False)
        if gate_mode == "all":
            self.base_prior.requires_grad_(False)
            self.context_basis.requires_grad_(False)
            self.energy_scale.requires_grad_(False)
            for parameter in self.context_encoder.parameters():
                parameter.requires_grad_(False)

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        sample_gates: bool | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        batch, _, height, width = x.shape
        spectrum = torch.fft.rfft2(x, norm="ortho")
        max_y = min(self.modes_y, height // 2)
        max_x = min(self.modes_x, spectrum.shape[-1])
        positive = spectrum[:, :, :max_y, :max_x]
        negative = spectrum[:, :, -max_y:, :max_x]
        selected = torch.cat([positive, negative], dim=2)

        prior_logits = self.base_prior[None, :, : 2 * max_y, :max_x]
        if self.use_context_prior:
            coefficients = self.context_encoder(context)
            basis = self.context_basis[:, :, : 2 * max_y, :max_x]
            prior_logits = prior_logits + torch.einsum(
                "br,rcyx->bcyx", coefficients, basis
            )
        if self.standardize_gate_logits:
            prior_logits = (
                prior_logits
                - prior_logits.mean(dim=(-3, -2, -1), keepdim=True)
            ) / (
                prior_logits.std(
                    dim=(-3, -2, -1), keepdim=True, correction=0
                )
                + 1.0e-6
            )
        if self.use_energy_update:
            energy = torch.log1p(selected.abs().square())
            centered = (
                energy - energy.mean(dim=(-3, -2, -1), keepdim=True)
            ) / (energy.std(dim=(-3, -2, -1), keepdim=True) + 1.0e-6)
            posterior_logits = (
                prior_logits + self.energy_scale.sigmoid() * centered
            )
        else:
            posterior_logits = prior_logits
        posterior = exact_budget_probabilities(
            posterior_logits, self.budget_ratio, self.temperature
        )
        prior = exact_budget_probabilities(
            prior_logits, self.budget_ratio, self.temperature
        )
        if self.gate_mode == "all":
            gate = torch.ones_like(posterior)
        elif self.gate_mode in ("deterministic_topk", "deterministic_topk_ste"):
            flat_score = posterior_logits.flatten(1)
            retained = max(1, int(round(self.budget_ratio * flat_score.shape[1])))
            indices = flat_score.topk(retained, dim=1).indices
            flat_gate = torch.zeros_like(flat_score)
            flat_gate.scatter_(1, indices, 1.0)
            hard_gate = flat_gate.reshape_as(posterior)
            if self.gate_mode == "deterministic_topk_ste":
                # Forward is exactly hard top-k; backward is the same
                # differentiable posterior path used by the stochastic gate.
                gate = hard_gate - posterior.detach() + posterior
            else:
                gate = hard_gate
        elif self.gate_mode == "soft_expected":
            # Deterministic mean-field control: train and infer with the soft
            # exact-budget posterior instead of Bernoulli samples or top-k.
            gate = posterior
        else:
            should_sample = self.training if sample_gates is None else sample_gates
            if should_sample:
                hard = (torch.rand_like(posterior) < posterior).to(posterior.dtype)
                gate = (
                    hard.detach() - posterior.detach() + posterior
                    if self.training
                    else hard
                )
            else:
                gate = posterior

        weight = torch.complex(
            self.weight_real[:, :, : 2 * max_y, :max_x],
            self.weight_imag[:, :, : 2 * max_y, :max_x],
        )
        mixed = torch.einsum("bixy,ioxy->boxy", selected * gate, weight)
        output_spectrum = torch.zeros(
            batch,
            self.width,
            height,
            spectrum.shape[-1],
            dtype=spectrum.dtype,
            device=x.device,
        )
        output_spectrum[:, :, :max_y, :max_x] = mixed[:, :, :max_y]
        output_spectrum[:, :, -max_y:, :max_x] = mixed[:, :, max_y:]
        output = torch.fft.irfft2(output_spectrum, s=(height, width), norm="ortho")
        kl_value = (
            bernoulli_kl(posterior, prior)
            if self.gate_mode == "stochastic"
            else posterior.new_zeros(())
        )
        retention_value = (
            posterior.mean()
            if self.gate_mode == "stochastic"
            else gate.mean()
        )
        return output, {
            "kl": kl_value,
            "retention": retention_value,
            "entropy": (
                -posterior.clamp(1e-6, 1 - 1e-6) * posterior.clamp(1e-6, 1 - 1e-6).log()
                -(1 - posterior).clamp(1e-6, 1 - 1e-6)
                * (1 - posterior).clamp(1e-6, 1 - 1e-6).log()
            ).mean(),
        }


class MultiScaleLocalMixer(nn.Module):
    """Local complement to the globally supported Fourier branch."""

    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.pointwise = nn.Conv2d(width, width, 1)
        self.depthwise3 = nn.Conv2d(
            width, width, kernel_size=3, padding=1, groups=width
        )
        self.depthwise5 = nn.Conv2d(
            width, width, kernel_size=5, padding=2, groups=width
        )
        self.project = nn.Sequential(
            nn.Conv2d(3 * width, width, 1),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.project(
            torch.cat(
                [self.pointwise(x), self.depthwise3(x), self.depthwise5(x)],
                dim=1,
            )
        )


class SCSIBBlock(nn.Module):
    def __init__(self, dropout: float = 0.05, expansion: int = 2, **kwargs) -> None:
        super().__init__()
        width = int(kwargs["width"])
        self.spectral = SCSIBSpectralConv2d(**kwargs)
        groups = 8 if width % 8 == 0 else 4 if width % 4 == 0 else 1
        self.pre_norm = nn.GroupNorm(groups, width)
        self.local = MultiScaleLocalMixer(width, dropout)
        self.mix_scale = nn.Parameter(torch.full((width, 1, 1), 1.0e-2))
        self.ffn_scale = nn.Parameter(torch.full((width, 1, 1), 1.0e-2))
        self.ffn = nn.Sequential(
            nn.GroupNorm(groups, width),
            nn.Conv2d(width, expansion * width, 1),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(expansion * width, width, 1),
        )

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        sample_gates: bool | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        normalized = self.pre_norm(x)
        spectral, stats = self.spectral(
            normalized, context, sample_gates=sample_gates
        )
        x = x + self.mix_scale * (spectral + self.local(normalized))
        x = x + self.ffn_scale * self.ffn(x)
        return x, stats


class SCSIBFNO(nn.Module):
    def __init__(
        self,
        channels: int = CHANNEL_COUNT,
        width: int = 48,
        depth: int = 4,
        modes_y: int = 16,
        modes_x: int = 16,
        context_rank: int = 4,
        budget_ratio: float = 0.30,
        temperature: float = 0.20,
        use_context_prior: bool = True,
        gate_mode: str = "stochastic",
        use_context_in_lift: bool = True,
        dropout: float = 0.05,
        standardize_gate_logits: bool = False,
        use_energy_update: bool = True,
    ) -> None:
        super().__init__()
        self.use_context_in_lift = use_context_in_lift
        # Two normalized spatial coordinates make the regional operator aware
        # of boundaries without tying it to a fixed grid resolution.
        lift_channels = channels + 2 + (CONTEXT_DIM if use_context_in_lift else 0)
        self.lift = nn.Conv2d(lift_channels, width, 1)
        block_args = dict(
            width=width,
            modes_y=modes_y,
            modes_x=modes_x,
            context_dim=CONTEXT_DIM,
            context_rank=context_rank,
            budget_ratio=budget_ratio,
            temperature=temperature,
            use_context_prior=use_context_prior,
            gate_mode=gate_mode,
            standardize_gate_logits=standardize_gate_logits,
            use_energy_update=use_energy_update,
        )
        self.blocks = nn.ModuleList(
            [SCSIBBlock(dropout=dropout, **block_args) for _ in range(depth)]
        )
        groups = 8 if width % 8 == 0 else 4 if width % 4 == 0 else 1
        self.final_norm = nn.GroupNorm(groups, width)
        self.head = nn.Sequential(
            nn.Conv2d(width, width * 2, 1),
            nn.GELU(),
            nn.Conv2d(width * 2, channels, 1),
        )

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        sample_gates: bool | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        context_map = context[:, :, None, None].expand(-1, -1, x.shape[-2], x.shape[-1])
        y_coord = torch.linspace(-1.0, 1.0, x.shape[-2], device=x.device, dtype=x.dtype)
        x_coord = torch.linspace(-1.0, 1.0, x.shape[-1], device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(y_coord, x_coord, indexing="ij")
        coordinates = torch.stack([yy, xx], dim=0)[None].expand(x.shape[0], -1, -1, -1)
        lift_inputs = [x, coordinates]
        if self.use_context_in_lift:
            lift_inputs.insert(1, context_map)
        hidden = self.lift(torch.cat(lift_inputs, dim=1))
        stats: list[dict[str, Tensor]] = []
        for block in self.blocks:
            hidden, block_stats = block(
                hidden, context, sample_gates=sample_gates
            )
            stats.append(block_stats)
        prediction = x + self.head(self.final_norm(hidden))
        return prediction, {
            key: torch.stack([item[key] for item in stats]).mean()
            for key in ("kl", "retention", "entropy")
        }


class StandardSpectralConv2d(nn.Module):
    """Canonical FNO spectral convolution with four quadrant weights."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes_y: int,
        modes_x: int,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_y = modes_y
        self.modes_x = modes_x
        scale = 1.0 / max(in_channels * out_channels, 1)
        shape = (in_channels, out_channels, modes_y, modes_x)

        def complex_weight() -> nn.Parameter:
            return nn.Parameter(
                scale * torch.complex(torch.randn(shape), torch.randn(shape))
            )

        self.weight1 = complex_weight()
        self.weight2 = complex_weight()
        self.weight3 = complex_weight()
        self.weight4 = complex_weight()

    def forward(self, x: Tensor) -> Tensor:
        batch, _, height, width = x.shape
        spectrum = torch.fft.rfft2(x, norm="ortho")
        max_y = min(self.modes_y, height // 2)
        max_x = min(self.modes_x, spectrum.shape[-1])
        output_spectrum = torch.zeros(
            batch,
            self.out_channels,
            height,
            spectrum.shape[-1],
            dtype=spectrum.dtype,
            device=x.device,
        )
        output_spectrum[:, :, :max_y, :max_x] = torch.einsum(
            "bixy,ioxy->boxy",
            spectrum[:, :, :max_y, :max_x],
            self.weight1[:, :, :max_y, :max_x],
        )
        output_spectrum[:, :, :max_y, -max_x:] = torch.einsum(
            "bixy,ioxy->boxy",
            spectrum[:, :, :max_y, -max_x:],
            self.weight2[:, :, :max_y, :max_x],
        )
        output_spectrum[:, :, -max_y:, :max_x] = torch.einsum(
            "bixy,ioxy->boxy",
            spectrum[:, :, -max_y:, :max_x],
            self.weight3[:, :, :max_y, :max_x],
        )
        output_spectrum[:, :, -max_y:, -max_x:] = torch.einsum(
            "bixy,ioxy->boxy",
            spectrum[:, :, -max_y:, -max_x:],
            self.weight4[:, :, :max_y, :max_x],
        )
        return torch.fft.irfft2(
            output_spectrum, s=(height, width), norm="ortho"
        )


class StandardFNOBlock(nn.Module):
    def __init__(self, width: int, modes_y: int, modes_x: int) -> None:
        super().__init__()
        self.spectral = StandardSpectralConv2d(width, width, modes_y, modes_x)
        self.pointwise = nn.Conv2d(width, width, 1)
        self.activation = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.spectral(x) + self.pointwise(x))


class StandardFNO(nn.Module):
    """Independent standard FNO baseline.

    The spectral core uses the canonical four-quadrant complex FNO weights.
    Task comparability with SC-SIB is preserved by using the same coordinate
    and context lift inputs and the same residual forecast output.  It has no
    gating, context prior, spectral-energy update or local mixer.
    """

    def __init__(
        self,
        channels: int = CHANNEL_COUNT,
        width: int = 48,
        depth: int = 4,
        modes_y: int = 16,
        modes_x: int = 16,
        context_dim: int = CONTEXT_DIM,
        use_context_in_lift: bool = True,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        self.use_context_in_lift = bool(use_context_in_lift)
        self.use_residual = bool(use_residual)
        lift_channels = channels + 2 + (context_dim if use_context_in_lift else 0)
        self.lift = nn.Conv2d(lift_channels, width, 1)
        self.blocks = nn.ModuleList(
            [StandardFNOBlock(width, modes_y, modes_x) for _ in range(depth)]
        )
        self.head = nn.Sequential(
            nn.Conv2d(width, width * 2, 1),
            nn.GELU(),
            nn.Conv2d(width * 2, channels, 1),
        )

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
        hidden = self.lift(torch.cat(lift_inputs, dim=1))
        for block in self.blocks:
            hidden = block(hidden)
        prediction = self.head(hidden)
        if self.use_residual:
            prediction = x + prediction
        zero = x.new_zeros(())
        return prediction, {
            "kl": zero,
            "retention": x.new_ones(()),
            "entropy": zero,
        }


@dataclass
class TrainConfig:
    output_dir: str
    train_start: str = "2017-01-01"
    train_end: str = "2021-12-31"
    validation_start: str = "2022-01-01"
    validation_end: str = "2022-12-31"
    test_start: str = "2023-01-01"
    test_end: str = "2023-12-31"
    epochs: int = 1
    batch_size: int = 1
    learning_rate: float = 2.0e-4
    weight_decay: float = 1.0e-5
    beta_kl: float = 1.0e-3
    beta_spectral: float = 5.0e-2
    objective: str = "v1"
    dust_weight: float = 2.0
    dust_mix: float = 0.20
    seed: int = SEED
    variant: str = "scsib"
    width: int = 64
    depth: int = 6
    modes_y: int = 18
    modes_x: int = 24
    context_rank: int = 8
    budget_ratio: float = 0.30
    temperature: float = 0.20
    dropout: float = 0.05
    max_train_steps: int = 0
    max_eval_steps: int = 0
    checkpoint_every_steps: int = 50
    interactive_login: bool = False
    resume: bool = False
    eval_only: bool = False
    skip_test: bool = False
    standardize_gate_logits: bool = False
    use_energy_update: bool = True


def batches(
    provider: MERRA2OnDemand,
    start: str,
    end: str,
    batch_size: int,
    start_after_time: np.datetime64 | None = None,
    memory_only: bool = True,
) -> Iterator[tuple[np.ndarray, np.ndarray, list[np.datetime64]]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    times: list[np.datetime64] = []
    for x, y, target_time in provider.iter_training_pairs(
        start, end, memory_only=memory_only
    ):
        if start_after_time is not None and target_time <= start_after_time:
            continue
        xs.append(transform_fields(x))
        ys.append(transform_fields(y))
        times.append(target_time)
        if len(xs) == batch_size:
            yield np.stack(xs), np.stack(ys), times.copy()
            xs.clear()
            ys.clear()
            times.clear()
    if xs:
        yield np.stack(xs), np.stack(ys), times


def tensor_batch(
    x_np: np.ndarray,
    y_np: np.ndarray,
    times: Sequence[np.datetime64],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    x = torch.from_numpy(x_np).to(device=device, non_blocking=True)
    y = torch.from_numpy(y_np).to(device=device, non_blocking=True)
    context = context_features(x, times)
    return x, y, context


def train_epoch(
    model: SCSIBFNO,
    provider: MERRA2OnDemand,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    device: torch.device,
    epoch: int,
    checkpoint_path: Path | None = None,
    resume_start: str | None = None,
    start_after_time: np.datetime64 | None = None,
    initial_step: int = 0,
    event_log_path: Path | None = None,
) -> dict[str, float]:
    model.train()
    totals = {
        "loss": 0.0,
        "mse": 0.0,
        "global_mse": 0.0,
        "dust_mse": 0.0,
        "spectral": 0.0,
        "kl": 0.0,
        "retention": 0.0,
    }
    steps = initial_step
    segment_steps = 0
    started = time.perf_counter()
    for x_np, y_np, times in batches(
        provider,
        resume_start or config.train_start,
        config.train_end,
        config.batch_size,
        start_after_time=start_after_time,
    ):
        x, y, context = tensor_batch(x_np, y_np, times, device)
        optimizer.zero_grad(set_to_none=True)
        prediction, stats = model(x, context)
        if config.objective == "v1":
            mse = F.mse_loss(prediction, y)
            global_mse = mse
            dust_mse = latitude_weighted_dust_mse(prediction, y)
        elif config.objective == "v1_1_dust":
            mse, global_mse, dust_mse = v11_dust_aware_combined_mse(
                prediction, y, dust_mix=config.dust_mix
            )
        elif config.objective == "thesis_v2":
            mse = latitude_channel_weighted_mse(
                prediction, y, dust_weight=config.dust_weight
            )
            global_mse = F.mse_loss(prediction, y)
            dust_mse = latitude_weighted_dust_mse(prediction, y)
        else:
            raise ValueError(f"unknown objective: {config.objective}")
        spectral = spectral_amplitude_loss(prediction, y)
        loss = (
            mse
            + config.beta_spectral * spectral
            + config.beta_kl * stats["kl"]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        steps += 1
        segment_steps += 1
        totals["loss"] += float(loss.detach())
        totals["mse"] += float(mse.detach())
        totals["global_mse"] += float(global_mse.detach())
        totals["dust_mse"] += float(dust_mse.detach())
        totals["spectral"] += float(spectral.detach())
        totals["kl"] += float(stats["kl"].detach())
        totals["retention"] += float(stats["retention"].detach())
        if steps % 10 == 0:
            event = {
                "phase": "train",
                "epoch": epoch,
                "step": steps,
                "resumed_from_step": initial_step,
                "segment_loss": totals["loss"] / segment_steps,
                "segment_global_mse": totals["global_mse"] / segment_steps,
                "segment_dust_mse": totals["dust_mse"] / segment_steps,
                "segment_retention": totals["retention"] / segment_steps,
                "elapsed_s": round(time.perf_counter() - started, 1),
                "last_target_time": str(times[-1]),
            }
            print(json.dumps(event), flush=True)
            if event_log_path is not None:
                with event_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event) + "\n")
        if (
            checkpoint_path is not None
            and config.checkpoint_every_steps
            and steps % config.checkpoint_every_steps == 0
        ):
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                config,
                [],
                progress={
                    "phase": "train",
                    "epoch": epoch,
                    "steps": steps,
                    "last_target_time": str(times[-1]),
                },
            )
        if config.max_train_steps and segment_steps >= config.max_train_steps:
            break
    if segment_steps == 0:
        raise RuntimeError("training stream produced no batches")
    return {key: value / segment_steps for key, value in totals.items()} | {
        "steps": steps,
        "steps_this_run": segment_steps,
        "resumed_from_step": initial_step,
    }


@torch.no_grad()
def evaluate(
    model: SCSIBFNO,
    provider: MERRA2OnDemand,
    start: str,
    end: str,
    batch_size: int,
    max_steps: int,
    device: torch.device,
    phase: str = "evaluation",
    progress_path: Path | None = None,
    checkpoint_every_steps: int = 50,
    resume: bool = False,
    event_log_path: Path | None = None,
) -> dict[str, object]:
    model.eval()
    squared_error = 0.0
    squared_target = 0.0
    absolute_error = 0.0
    persistence_squared_error = 0.0
    latitude_squared_error = 0.0
    dust_squared_error = [0.0, 0.0]
    dust_squared_target = [0.0, 0.0]
    dust_absolute_error = [0.0, 0.0]
    dust_latitude_squared_error = [0.0, 0.0]
    dust_element_count = 0
    element_count = 0
    retention = 0.0
    kl = 0.0
    steps = 0
    start_after_time: np.datetime64 | None = None
    resume_start = start
    if resume and progress_path is not None and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("phase") != phase:
            raise RuntimeError(
                f"cannot resume {phase} from {progress.get('phase')} progress"
            )
        squared_error = float(progress["squared_error"])
        squared_target = float(progress["squared_target"])
        absolute_error = float(progress.get("absolute_error", 0.0))
        persistence_squared_error = float(
            progress.get("persistence_squared_error", 0.0)
        )
        latitude_squared_error = float(
            progress.get("latitude_squared_error", 0.0)
        )
        dust_squared_error = [
            float(value)
            for value in progress.get("dust_squared_error", [0.0, 0.0])
        ]
        dust_squared_target = [
            float(value)
            for value in progress.get("dust_squared_target", [0.0, 0.0])
        ]
        dust_absolute_error = [
            float(value)
            for value in progress.get("dust_absolute_error", [0.0, 0.0])
        ]
        dust_latitude_squared_error = [
            float(value)
            for value in progress.get(
                "dust_latitude_squared_error", [0.0, 0.0]
            )
        ]
        dust_element_count = int(progress.get("dust_element_count", 0))
        element_count = int(progress.get("element_count", 0))
        retention = float(progress["retention"])
        kl = float(progress["kl"])
        steps = int(progress["steps"])
        start_after_time = np.datetime64(progress["last_target_time"])
        resume_start = str(start_after_time.astype("datetime64[D]"))
        print(
            json.dumps(
                {
                    "phase": f"resume_{phase}",
                    "step": steps,
                    "last_target_time": str(start_after_time),
                    "resume_start": resume_start,
                }
            ),
            flush=True,
        )
    started = time.perf_counter()
    for x_np, y_np, times in batches(
        provider,
        resume_start,
        end,
        batch_size,
        start_after_time=start_after_time,
    ):
        x, y, context = tensor_batch(x_np, y_np, times, device)
        prediction, stats = model(x, context)
        difference = prediction - y
        squared_error += float(difference.square().sum())
        squared_target += float(y.square().sum())
        absolute_error += float(difference.abs().sum())
        persistence_squared_error += float((x - y).square().sum())
        latitudes = torch.linspace(
            15.0,
            60.0,
            y.shape[-2],
            device=y.device,
            dtype=y.dtype,
        )
        area = torch.cos(torch.deg2rad(latitudes)).clamp_min(1.0e-6)
        area = area / area.mean()
        latitude_squared_error += float(
            (difference.square() * area[None, None, :, None]).sum()
        )
        dust_difference = difference[:, list(DUST_CHANNELS)]
        dust_target = y[:, list(DUST_CHANNELS)]
        batch_dust_squared = dust_difference.square().sum(dim=(0, 2, 3))
        batch_dust_target = dust_target.square().sum(dim=(0, 2, 3))
        batch_dust_absolute = dust_difference.abs().sum(dim=(0, 2, 3))
        batch_dust_latitude = (
            dust_difference.square() * area[None, None, :, None]
        ).sum(dim=(0, 2, 3))
        for index in range(len(DUST_CHANNELS)):
            dust_squared_error[index] += float(batch_dust_squared[index])
            dust_squared_target[index] += float(batch_dust_target[index])
            dust_absolute_error[index] += float(batch_dust_absolute[index])
            dust_latitude_squared_error[index] += float(
                batch_dust_latitude[index]
            )
        dust_element_count += int(
            y.shape[0] * y.shape[-2] * y.shape[-1]
        )
        element_count += y.numel()
        retention += float(stats["retention"])
        kl += float(stats["kl"])
        steps += 1
        if steps % 10 == 0:
            event = {
                "phase": phase,
                "step": steps,
                "nrmse_so_far": math.sqrt(
                    squared_error / max(squared_target, 1.0e-12)
                ),
                "retention_so_far": retention / steps,
                "elapsed_s": round(time.perf_counter() - started, 1),
                "last_target_time": str(times[-1]),
            }
            print(json.dumps(event), flush=True)
            if event_log_path is not None:
                with event_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event) + "\n")
        if (
            progress_path is not None
            and checkpoint_every_steps
            and steps % checkpoint_every_steps == 0
        ):
            progress = {
                "phase": phase,
                "steps": steps,
                "squared_error": squared_error,
                "squared_target": squared_target,
                "absolute_error": absolute_error,
                "persistence_squared_error": persistence_squared_error,
                "latitude_squared_error": latitude_squared_error,
                "dust_squared_error": dust_squared_error,
                "dust_squared_target": dust_squared_target,
                "dust_absolute_error": dust_absolute_error,
                "dust_latitude_squared_error": dust_latitude_squared_error,
                "dust_element_count": dust_element_count,
                "element_count": element_count,
                "retention": retention,
                "kl": kl,
                "last_target_time": str(times[-1]),
            }
            partial = progress_path.with_suffix(progress_path.suffix + ".partial")
            partial.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            os.replace(partial, progress_path)
        if max_steps and steps >= max_steps:
            break
    if steps == 0:
        raise RuntimeError("evaluation stream produced no batches")
    metrics = {
        "nrmse": math.sqrt(squared_error / max(squared_target, 1.0e-12)),
        "rmse": math.sqrt(squared_error / max(element_count, 1)),
        "latitude_weighted_rmse": math.sqrt(
            latitude_squared_error / max(element_count, 1)
        ),
        "mae": absolute_error / max(element_count, 1),
        "skill_vs_persistence": 1.0
        - squared_error / max(persistence_squared_error, 1.0e-12),
        "retention": retention / steps,
        "kl": kl / steps,
        "steps": steps,
    }
    dust_names = ("DUEXTTAU", "DUSMASS")
    metrics["dust"] = {
        name: {
            "nrmse": math.sqrt(
                dust_squared_error[index]
                / max(dust_squared_target[index], 1.0e-12)
            ),
            "rmse": math.sqrt(
                dust_squared_error[index] / max(dust_element_count, 1)
            ),
            "latitude_weighted_rmse": math.sqrt(
                dust_latitude_squared_error[index]
                / max(dust_element_count, 1)
            ),
            "mae": dust_absolute_error[index] / max(dust_element_count, 1),
        }
        for index, name in enumerate(dust_names)
    }
    if progress_path is not None:
        progress_path.unlink(missing_ok=True)
    return metrics


def save_checkpoint(
    path: Path,
    model: SCSIBFNO,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    history: list[dict],
    progress: dict | None = None,
) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(config),
            "history": history,
            "progress": progress,
        },
        partial,
    )
    os.replace(partial, path)


def run(config: TrainConfig) -> dict:
    seed_everything(config.seed)
    output = Path(config.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    provider = MERRA2OnDemand(output / "no_raw_data_cache")
    if config.interactive_login:
        login_strategy = "interactive"
    elif os.environ.get("EARTHDATA_TOKEN") or (
        os.environ.get("EARTHDATA_USERNAME")
        and os.environ.get("EARTHDATA_PASSWORD")
    ):
        login_strategy = "environment"
    else:
        login_strategy = "netrc"
    provider.authenticate(strategy=login_strategy)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config.variant not in MODEL_VARIANTS:
        raise ValueError(f"unknown model variant: {config.variant}")
    use_context_prior = config.variant in ("scsib", "deterministic_topk")
    gate_mode = {
        "scsib": "stochastic",
        "scsib_no_context_prior": "stochastic",
        "deterministic_topk": "deterministic_topk",
        "fno": "all",
    }[config.variant]
    model = SCSIBFNO(
        width=config.width,
        depth=config.depth,
        modes_y=config.modes_y,
        modes_x=config.modes_x,
        context_rank=config.context_rank,
        budget_ratio=config.budget_ratio,
        temperature=config.temperature,
        use_context_prior=use_context_prior,
        gate_mode=gate_mode,
        use_context_in_lift=config.variant != "fno",
        dropout=config.dropout,
        standardize_gate_logits=getattr(
            config, "standardize_gate_logits", False
        ),
        use_energy_update=getattr(config, "use_energy_update", True),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history: list[dict] = []
    resume_start: str | None = None
    start_after_time: np.datetime64 | None = None
    initial_step = 0
    progress_path = output / "latest_progress.pt"
    if config.eval_only:
        checkpoint_path = output / "latest.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"evaluation-only mode requires {checkpoint_path}"
            )
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint["model"])
        history = checkpoint.get("history") or []
        if not history or "validation" not in history[-1]:
            raise RuntimeError("latest.pt has no completed validation metrics")
        test_metrics = evaluate(
            model,
            provider,
            config.test_start,
            config.test_end,
            config.batch_size,
            config.max_eval_steps,
            device,
            phase="test",
            progress_path=output / "test_progress.json",
            checkpoint_every_steps=config.checkpoint_every_steps,
            resume=config.resume,
            event_log_path=output / "test_events.jsonl",
        )
        summary = {
            "device": str(device),
            "raw_data_saved_locally": False,
            "config": asdict(config),
            "history": history,
            "test": test_metrics,
        }
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
    if config.resume and progress_path.exists():
        checkpoint = torch.load(
            progress_path, map_location=device, weights_only=False
        )
        progress = checkpoint.get("progress") or {}
        if progress.get("phase") != "train":
            raise RuntimeError(
                f"cannot resume unsupported phase: {progress.get('phase')}"
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint.get("history") or []
        initial_step = int(progress["steps"])
        start_after_time = np.datetime64(progress["last_target_time"])
        resume_start = str(start_after_time.astype("datetime64[D]"))
        print(
            json.dumps(
                {
                    "phase": "resume",
                    "step": initial_step,
                    "last_target_time": str(start_after_time),
                    "resume_start": resume_start,
                }
            ),
            flush=True,
        )
    for epoch in range(1, config.epochs + 1):
        train_metrics = train_epoch(
            model,
            provider,
            optimizer,
            config,
            device,
            epoch,
            checkpoint_path=progress_path,
            resume_start=resume_start,
            start_after_time=start_after_time,
            initial_step=initial_step,
            event_log_path=output / "training_events.jsonl",
        )
        save_checkpoint(
            output / "after_train.pt",
            model,
            optimizer,
            config,
            history,
            progress={"phase": "train_complete", "epoch": epoch},
        )
        validation_metrics = evaluate(
            model,
            provider,
            config.validation_start,
            config.validation_end,
            config.batch_size,
            config.max_eval_steps,
            device,
            phase="validation",
            progress_path=output / "validation_progress.json",
            checkpoint_every_steps=config.checkpoint_every_steps,
            resume=config.resume,
            event_log_path=output / "validation_events.jsonl",
        )
        record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(record)
        print(json.dumps(record, indent=2), flush=True)
        save_checkpoint(output / "latest.pt", model, optimizer, config, history)

    if config.skip_test:
        summary = {
            "device": str(device),
            "raw_data_saved_locally": False,
            "config": asdict(config),
            "history": history,
            "test": None,
            "status": "validation_complete_test_not_run",
        }
        (output / "validation_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary

    test_metrics = evaluate(
        model,
        provider,
        config.test_start,
        config.test_end,
        config.batch_size,
        config.max_eval_steps,
        device,
        phase="test",
        progress_path=output / "test_progress.json",
        checkpoint_every_steps=config.checkpoint_every_steps,
        resume=config.resume,
        event_log_path=output / "test_events.jsonl",
    )
    summary = {
        "device": str(device),
        "raw_data_saved_locally": False,
        "config": asdict(config),
        "history": history,
        "test": test_metrics,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(description=__doc__)
    item.add_argument("--output-dir", required=True)
    item.add_argument("--interactive-login", action="store_true")
    item.add_argument("--resume", action="store_true")
    item.add_argument("--eval-only", action="store_true")
    item.add_argument("--skip-test", action="store_true")
    item.add_argument("--epochs", type=int, default=1)
    item.add_argument("--batch-size", type=int, default=1)
    item.add_argument("--width", type=int, default=64)
    item.add_argument("--depth", type=int, default=6)
    item.add_argument("--modes-y", type=int, default=18)
    item.add_argument("--modes-x", type=int, default=24)
    item.add_argument("--context-rank", type=int, default=8)
    item.add_argument("--budget-ratio", type=float, default=0.30)
    item.add_argument("--temperature", type=float, default=0.20)
    item.add_argument("--beta-kl", type=float, default=1.0e-3)
    item.add_argument("--beta-spectral", type=float, default=5.0e-2)
    item.add_argument(
        "--objective",
        choices=("v1", "v1_1_dust", "thesis_v2"),
        default="v1",
    )
    item.add_argument("--dust-weight", type=float, default=2.0)
    item.add_argument("--dust-mix", type=float, default=0.20)
    item.add_argument("--seed", type=int, default=SEED)
    item.add_argument("--variant", choices=MODEL_VARIANTS, default="scsib")
    item.add_argument("--dropout", type=float, default=0.05)
    item.add_argument("--learning-rate", type=float, default=2.0e-4)
    item.add_argument("--max-train-steps", type=int, default=0)
    item.add_argument("--max-eval-steps", type=int, default=0)
    item.add_argument("--checkpoint-every-steps", type=int, default=50)
    item.add_argument("--train-start", default="2017-01-01")
    item.add_argument("--train-end", default="2021-12-31")
    item.add_argument("--validation-start", default="2022-01-01")
    item.add_argument("--validation-end", default="2022-12-31")
    item.add_argument("--test-start", default="2023-01-01")
    item.add_argument("--test-end", default="2023-12-31")
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config = TrainConfig(
        output_dir=args.output_dir,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
        validation_start=args.validation_start,
        validation_end=args.validation_end,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        beta_kl=args.beta_kl,
        beta_spectral=args.beta_spectral,
        objective=args.objective,
        dust_weight=args.dust_weight,
        dust_mix=args.dust_mix,
        seed=args.seed,
        variant=args.variant,
        width=args.width,
        depth=args.depth,
        modes_y=args.modes_y,
        modes_x=args.modes_x,
        context_rank=args.context_rank,
        budget_ratio=args.budget_ratio,
        temperature=args.temperature,
        dropout=args.dropout,
        max_train_steps=args.max_train_steps,
        max_eval_steps=args.max_eval_steps,
        checkpoint_every_steps=args.checkpoint_every_steps,
        interactive_login=args.interactive_login,
        resume=args.resume,
        eval_only=args.eval_only,
        skip_test=args.skip_test,
    )
    try:
        print(json.dumps(run(config), indent=2))
    except Exception:
        output = Path(args.output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        (output / "failure.log").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

