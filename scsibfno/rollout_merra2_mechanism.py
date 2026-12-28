"""Autoregressive 3/6/12/24-hour rollout diagnostics for mechanism variants.

Starts are chosen from the 2022 validation year, one start per day by default.
The model is always fed its own previous prediction; truth is used only for
error accumulation.  The expected posterior gate is used, matching the
training summaries and the original CMAME rollout convention.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import xarray as xr

from .evaluate_merra2_mechanism import load_model
from .merra2_stream import MERRA2OnDemand, default_compact_cache_root, iter_days
from .train_merra2_mechanism import (
    BASELINE_VARIANTS,
    VARIANT_SPECS,
    output_name,
)
from .train_merra2_scsib import context_features, transform_fields
from .train_merra2_v11_multimix import (
    atomic_json_save,
    evaluation_metrics,
    new_evaluation_state,
    update_evaluation_state,
)


def evaluate_rollout(args: argparse.Namespace) -> dict:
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
            else output_root / "mechanism_rollout_no_raw_cache"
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

    runs = {}
    for variant in args.variants:
        output = output_root / output_name(variant, args.seed)
        if not (output / "latest.pt").exists():
            raise FileNotFoundError(f"missing {output / 'latest.pt'}")
        model, checkpoint = load_model(output, device)
        runs[variant] = {
            "model": model,
            "config": checkpoint["config"],
            "output": output,
        }

    horizon = max(int(args.horizon), 1)
    start_indices = tuple(sorted(set(int(value) for value in args.start_indices)))
    states = {
        variant: {
            step: new_evaluation_state() for step in range(1, horizon + 1)
        }
        for variant in args.variants
    }
    counts = {
        variant: {step: 0 for step in range(1, horizon + 1)}
        for variant in args.variants
    }
    days = list(iter_days(args.validation_start, args.validation_end))
    pairs_seen = 0
    starts_seen = 0
    last_target_time = ""
    day_records: list[dict] = []

    if len(days) < 2:
        raise RuntimeError("rollout requires at least two validation days")

    if use_compact_cache and offline_cache:
        get_day = lambda day: provider.training_day(day, prepare=False)
    elif use_compact_cache:
        get_day = provider.training_day
    else:
        get_day = provider.stream_training_day
    with torch.no_grad():
        current_raw = get_day(days[0])
        for day_index in range(len(days) - 1):
            next_raw = get_day(days[day_index + 1])
            combined = xr.concat([current_raw, next_raw], dim="time")
            transformed = torch.from_numpy(
                transform_fields(np.asarray(combined.values))
            ).to(device)
            startable = [
                start_index
                for start_index in start_indices
                if start_index + horizon < combined.sizes["time"]
            ]
            if startable:
                pairs_seen += 1
                day_records.append(
                    {
                        "day": days[day_index].isoformat(),
                        "starts": startable,
                    }
                )
                for start_index in startable:
                    x0 = transformed[start_index].unsqueeze(0)
                    target_times = [
                        np.datetime64(
                            combined.time.values[start_index + step], "s"
                        )
                        for step in range(1, horizon + 1)
                    ]
                    for variant, item in runs.items():
                        model = item["model"]
                        current = x0
                        for step in range(1, horizon + 1):
                            target_time = target_times[step - 1]
                            context = context_features(current, [target_time])
                            prediction, stats = model(current, context)
                            target = transformed[start_index + step].unsqueeze(0)
                            update_evaluation_state(
                                states[variant][step],
                                prediction,
                                target,
                                x0,
                                stats,
                            )
                            counts[variant][step] += 1
                            current = prediction
                    starts_seen += 1
                    last_target_time = str(target_times[-1])
            current_raw = next_raw
            if args.max_days and pairs_seen >= args.max_days:
                break

    result: dict[str, object] = {
        "seed": args.seed,
        "validation_start": args.validation_start,
        "validation_end": args.validation_end,
        "horizon_steps": horizon,
        "horizon_hours": [3 * step for step in range(1, horizon + 1)],
        "starts": starts_seen,
        "pairs_seen": pairs_seen,
        "last_target_time": last_target_time,
        "days": day_records,
        "variants": {},
    }
    for variant, item in runs.items():
        result["variants"][variant] = {
            "output": str(item["output"]),
            "config": item["config"],
            "metrics_by_step": {
                str(step): evaluation_metrics(
                    states[variant][step], counts[variant][step]
                )
                for step in range(1, horizon + 1)
            },
        }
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
        choices=tuple(VARIANT_SPECS),
        default=list(BASELINE_VARIANTS),
    )
    item.add_argument("--seed", type=int, default=20261123)
    item.add_argument("--horizon", type=int, default=8)
    item.add_argument("--start-indices", type=int, nargs="+", default=[0])
    item.add_argument("--max-days", type=int, default=0)
    item.add_argument("--validation-start", default="2022-01-01")
    item.add_argument("--validation-end", default="2022-12-31")
    item.add_argument("--output")
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    result = evaluate_rollout(args)
    output = (
        Path(args.output)
        if args.output
        else Path(args.output_root).resolve()
        / f"mechanism_rollout_seed_{args.seed}_h{args.horizon}.json"
    )
    atomic_json_save(result, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "starts": result["starts"],
                "horizon_steps": result["horizon_steps"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
