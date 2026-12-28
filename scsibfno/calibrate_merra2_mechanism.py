"""Calibration diagnostics for stochastic mechanism variants.

Only hard-sampled gate ensembles are used here.  The expected soft gate is a
deterministic mean prediction and must not be presented as a predictive
distribution.  The diagnostics follow the original CMAME negative-result
protocol: 50/80/90% empirical coverage, CRPS, spread-skill ratio and a PIT
histogram.  Gate randomness is not claimed to be complete forecast
uncertainty.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Sequence

import torch

from .merra2_stream import MERRA2OnDemand, default_compact_cache_root
from .train_merra2_scsib import batches, tensor_batch
from .train_merra2_v11_multimix import atomic_json_save
from .evaluate_merra2_mechanism import (
    STOCHASTIC_VARIANTS,
    load_model,
    target_dust_record,
)
from .train_merra2_mechanism import output_name


COVERAGE_LEVELS = (0.50, 0.80, 0.90)
PIT_BINS = 10


def sorted_quantile(sorted_values: torch.Tensor, q: float) -> torch.Tensor:
    """Linear-interpolated quantile along the ensemble dimension."""
    members = sorted_values.shape[0]
    position = q * (members - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    fraction = position - lower
    if lower == upper:
        return sorted_values[lower]
    return (
        sorted_values[lower] * (1.0 - fraction)
        + sorted_values[upper] * fraction
    )


def calibrate(args: argparse.Namespace) -> dict:
    output_root = Path(args.output_root).resolve()
    use_compact_cache = not bool(getattr(args, "no_compact_cache", False))
    offline_cache = bool(getattr(args, "offline_cache", False))
    if offline_cache and not use_compact_cache:
        raise ValueError("--offline-cache requires the compact cache")
    if use_compact_cache:
        cache_root = (
            Path(args.compact_cache_root).expanduser().resolve()
            if getattr(args, "compact_cache_root", None)
            else default_compact_cache_root(output_root)
        )
    else:
        cache_root = (
            Path(args.cache_root).resolve()
            if args.cache_root
            else output_root / "mechanism_calibration_no_raw_cache"
        )
    provider = MERRA2OnDemand(cache_root)
    if not offline_cache:
        if os.environ.get("EARTHDATA_TOKEN") or (
            os.environ.get("EARTHDATA_USERNAME")
            and os.environ.get("EARTHDATA_PASSWORD")
        ):
            strategy = "environment"
        else:
            strategy = "netrc"
        provider.authenticate(strategy=strategy)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variants = tuple(args.variants)
    if not variants or any(v not in STOCHASTIC_VARIANTS for v in variants):
        raise ValueError(
            "calibration is only defined for stochastic variants: "
            f"{sorted(STOCHASTIC_VARIANTS)}"
        )
    runs = {}
    for variant in variants:
        output = output_root / output_name(variant, args.seed)
        if not (output / "latest.pt").exists():
            raise FileNotFoundError(f"missing {output / 'latest.pt'}")
        model, checkpoint = load_model(output, device)
        runs[variant] = {
            "model": model,
            "config": checkpoint["config"],
            "output": output,
        }

    members = max(int(args.ensemble_samples), 2)
    batch_stride = max(int(getattr(args, "batch_stride", 1)), 1)
    batches_iterated = 0
    stats = {
        variant: {
            "batches": 0,
            "elements": 0,
            "coverage": {level: 0 for level in COVERAGE_LEVELS},
            "crps_sum": 0.0,
            "mse_sum": 0.0,
            "variance_sum": 0.0,
            "pit_histogram": torch.zeros(PIT_BINS, dtype=torch.float64),
            "per_batch": [],
        }
        for variant in variants
    }
    last_target_time = ""
    batches_seen = 0

    with torch.no_grad():
        for x_np, y_np, times in batches(
            provider,
            args.validation_start,
            args.validation_end,
            args.batch_size,
            memory_only=not use_compact_cache,
        ):
            batches_iterated += 1
            if (batches_iterated - 1) % batch_stride != 0:
                continue
            x, y, context = tensor_batch(x_np, y_np, times, device)
            batches_seen += 1
            last_target_time = str(times[-1])
            target_record = target_dust_record(y, last_target_time)
            for variant, item in runs.items():
                model = item["model"]
                predictions = []
                for _ in range(members):
                    prediction, _ = model(x, context, sample_gates=True)
                    predictions.append(prediction)
                ensemble = torch.stack(predictions, dim=0)
                mean_prediction = ensemble.mean(dim=0)
                sorted_ensemble = torch.sort(ensemble, dim=0).values
                element_count = int(y.numel())

                state = stats[variant]
                state["batches"] += 1
                state["elements"] += element_count

                batch_coverages = {}
                for level in COVERAGE_LEVELS:
                    tail = (1.0 - level) / 2.0
                    lower = sorted_quantile(sorted_ensemble, tail)
                    upper = sorted_quantile(sorted_ensemble, 1.0 - tail)
                    coverage = (
                        (y >= lower) & (y <= upper)
                    ).sum().item()
                    state["coverage"][level] += coverage
                    batch_coverages[level] = coverage / element_count

                absolute = (ensemble - y.unsqueeze(0)).abs().mean(dim=0)
                ranks = (
                    2.0 * torch.arange(1, members + 1, device=y.device, dtype=y.dtype)
                    - members
                    - 1.0
                ).reshape((members,) + (1,) * (ensemble.ndim - 1))
                crps_field = absolute - (
                    ranks * sorted_ensemble
                ).sum(dim=0) / (members * members)
                crps_sum = float(crps_field.sum())
                state["crps_sum"] += crps_sum

                mse_sum = float((mean_prediction - y).square().sum())
                state["mse_sum"] += mse_sum
                variance_sum = float(
                    ensemble.var(dim=0, unbiased=True).sum()
                )
                state["variance_sum"] += variance_sum

                pit = (
                    (ensemble <= y.unsqueeze(0)).float().mean(dim=0)
                )
                hist = torch.histc(
                    pit.detach().float().cpu(),
                    bins=PIT_BINS,
                    min=0.0,
                    max=1.0,
                )
                state["pit_histogram"] += hist.to(torch.float64)

                state["per_batch"].append(
                    {
                        **target_record,
                        "coverage_50": batch_coverages[0.50],
                        "coverage_80": batch_coverages[0.80],
                        "coverage_90": batch_coverages[0.90],
                        "crps": crps_sum / element_count,
                        "rmse": math.sqrt(mse_sum / element_count),
                        "spread": math.sqrt(variance_sum / element_count),
                        "elements": element_count,
                    }
                )
            if args.max_batches and batches_seen >= args.max_batches:
                break

    result: dict[str, object] = {
        "seed": args.seed,
        "validation_start": args.validation_start,
        "validation_end": args.validation_end,
        "ensemble_samples": members,
        "batches": batches_seen,
        "batches_iterated": batches_iterated,
        "batch_stride": batch_stride,
        "last_target_time": last_target_time,
        "variants": {},
    }
    for variant, item in runs.items():
        state = stats[variant]
        elements = max(state["elements"], 1)
        histogram = state["pit_histogram"]
        histogram = histogram / histogram.sum().clamp_min(1.0)
        entry = {
            "output": str(item["output"]),
            "config": item["config"],
            "ensemble_samples": members,
            "batches": state["batches"],
            "elements": state["elements"],
            "coverage_50": state["coverage"][0.50] / elements,
            "coverage_80": state["coverage"][0.80] / elements,
            "coverage_90": state["coverage"][0.90] / elements,
            "crps": state["crps_sum"] / elements,
            "spread": math.sqrt(state["variance_sum"] / elements),
            "rmse": math.sqrt(state["mse_sum"] / elements),
            "spread_skill_ratio": (
                math.sqrt(state["variance_sum"] / elements)
                / max(math.sqrt(state["mse_sum"] / elements), 1.0e-12)
            ),
            "pit_histogram": [float(value) for value in histogram],
            "pit_ece": float((histogram - 1.0 / PIT_BINS).abs().mean()),
            "per_batch": state["per_batch"],
        }
        result["variants"][variant] = entry
    return result


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(description=__doc__)
    item.add_argument("--output-root", required=True)
    item.add_argument("--cache-root")
    item.add_argument("--compact-cache-root")
    item.add_argument("--no-compact-cache", action="store_true")
    item.add_argument(
        "--offline-cache",
        action="store_true",
        help="read only from a complete compact daily cache; skip Earthdata authentication",
    )
    item.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(STOCHASTIC_VARIANTS),
        default=["scsib", "scsib_no_context_prior"],
    )
    item.add_argument("--seed", type=int, default=20261123)
    item.add_argument("--ensemble-samples", type=int, default=16)
    item.add_argument("--batch-size", type=int, default=2)
    item.add_argument("--max-batches", type=int, default=0)
    item.add_argument("--batch-stride", type=int, default=1)
    item.add_argument("--validation-start", default="2022-01-01")
    item.add_argument("--validation-end", default="2022-12-31")
    item.add_argument("--output")
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    result = calibrate(args)
    output = (
        Path(args.output)
        if args.output
        else Path(args.output_root).resolve()
        / f"mechanism_calibration_seed_{args.seed}_k{args.ensemble_samples}.json"
    )
    atomic_json_save(result, output)
    print(json.dumps({"output": str(output), "batches": result["batches"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
