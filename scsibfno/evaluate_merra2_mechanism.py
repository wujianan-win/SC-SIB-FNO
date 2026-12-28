"""Evaluate mechanism ablations on the 2022 validation stream.

The training summaries report the *expected* posterior gate.  This script
reports both the expected gate and, for stochastic variants, hard-sampled
gates (K samples, both per-sample and ensemble-mean metrics).  This prevents a
soft expected mask from being compared silently with a deterministic hard
top-k mask.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .merra2_stream import MERRA2OnDemand, default_compact_cache_root
from .train_merra2_mechanism import (
    BASELINE_VARIANTS,
    VARIANT_SPECS,
    model_for,
    output_name,
)
from .train_merra2_scsib import TrainConfig, batches, tensor_batch
from .train_merra2_v11_multimix import (
    atomic_json_save,
    evaluation_metrics,
    new_evaluation_state,
    update_evaluation_state,
)


STOCHASTIC_VARIANTS = {
    variant
    for variant, spec in VARIANT_SPECS.items()
    if spec["gate_mode"] == "stochastic"
}
STATE_RECORD_KEYS = (
    "squared_error",
    "squared_target",
    "absolute_error",
    "persistence_squared_error",
    "latitude_squared_error",
    "dust_squared_error",
    "dust_squared_target",
    "dust_absolute_error",
    "dust_latitude_squared_error",
    "element_count",
    "dust_element_count",
)


def state_record(state: dict) -> dict:
    """Additive enough for a later time-block bootstrap."""
    return {key: state[key] for key in STATE_RECORD_KEYS}


def target_dust_record(y: torch.Tensor, target_time: str) -> dict:
    """Raw area-weighted mean dust state of the forecast target.

    These two values let a separate analysis classify dust-event vs
    non-event validation batches without re-streaming the data.
    """
    latitudes = torch.linspace(
        15.0,
        60.0,
        y.shape[-2],
        device=y.device,
        dtype=y.dtype,
    )
    area = torch.cos(torch.deg2rad(latitudes)).clamp_min(1.0e-6)
    area = area / area.mean()
    due = (
        (torch.expm1(y[:, 3].clamp_min(0.0)) * area[None, :, None]).mean()
        / 10.0
    )
    dus = (
        (torch.expm1(y[:, 8].clamp_min(0.0)) * area[None, :, None]).mean()
        / 1.0e9
    )
    return {
        "last_target_time": target_time,
        "target_duexttau_mean_raw": float(due),
        "target_dusmass_mean_raw": float(dus),
    }


def load_model(output: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(
        output / "latest.pt", map_location=device, weights_only=False
    )
    config = TrainConfig(**checkpoint["config"])
    model = model_for(config, device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def evaluate(args: argparse.Namespace) -> dict:
    output_root = Path(args.output_root).resolve()
    use_compact_cache = not bool(getattr(args, "no_compact_cache", False))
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
            else output_root / "mechanism_eval_no_raw_cache"
        )
    provider = MERRA2OnDemand(cache_root)
    if not bool(getattr(args, "offline_cache", False)):
        if os.environ.get("EARTHDATA_TOKEN") or (
            os.environ.get("EARTHDATA_USERNAME")
            and os.environ.get("EARTHDATA_PASSWORD")
        ):
            login_strategy = "environment"
        else:
            login_strategy = "netrc"
        provider.authenticate(strategy=login_strategy)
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

    samples = max(int(args.samples), 1)
    expected_states = {variant: new_evaluation_state() for variant in args.variants}
    hard_single_states = {variant: new_evaluation_state() for variant in args.variants}
    hard_ensemble_states = {
        variant: new_evaluation_state() for variant in args.variants
    }
    expected_batches = 0
    hard_single_samples = {variant: 0 for variant in args.variants}
    hard_ensemble_batches = {variant: 0 for variant in args.variants}
    last_target_time = ""
    per_batch = bool(getattr(args, "per_batch", False))
    target_records: list[dict] = []
    per_batch_variants = {
        variant: {"expected": [], "hard_single": [], "hard_ensemble": []}
        for variant in args.variants
    }

    with torch.no_grad():
        for x_np, y_np, times in batches(
            provider,
            args.validation_start,
            args.validation_end,
            args.batch_size,
            memory_only=not use_compact_cache,
        ):
            x, y, context = tensor_batch(x_np, y_np, times, device)
            expected_batches += 1
            last_target_time = str(times[-1])
            if per_batch:
                target_records.append(
                    target_dust_record(y, last_target_time)
                )
            for variant, item in runs.items():
                model = item["model"]
                prediction, stats = model(x, context)
                update_evaluation_state(
                    expected_states[variant], prediction, y, x, stats
                )
                if per_batch:
                    batch_state = new_evaluation_state()
                    update_evaluation_state(
                        batch_state, prediction, y, x, stats
                    )
                    per_batch_variants[variant]["expected"].append(
                        state_record(batch_state)
                    )
                if bool(getattr(args, "expected_only", False)):
                    continue
                if variant not in STOCHASTIC_VARIANTS:
                    continue

                sample_predictions = []
                sample_stats = []
                batch_single_state = (
                    new_evaluation_state() if per_batch else None
                )
                for _ in range(samples):
                    sampled, sampled_stats = model(
                        x, context, sample_gates=True
                    )
                    sample_predictions.append(sampled)
                    sample_stats.append(sampled_stats)
                    update_evaluation_state(
                        hard_single_states[variant],
                        sampled,
                        y,
                        x,
                        sampled_stats,
                    )
                    if batch_single_state is not None:
                        update_evaluation_state(
                            batch_single_state,
                            sampled,
                            y,
                            x,
                            sampled_stats,
                        )
                hard_single_samples[variant] += samples
                if batch_single_state is not None:
                    per_batch_variants[variant]["hard_single"].append(
                        state_record(batch_single_state)
                    )
                ensemble = torch.stack(sample_predictions, dim=0).mean(dim=0)
                ensemble_stats = {
                    "retention": torch.stack(
                        [item_stats["retention"] for item_stats in sample_stats]
                    ).mean(),
                    "kl": torch.stack(
                        [item_stats["kl"] for item_stats in sample_stats]
                    ).mean(),
                }
                update_evaluation_state(
                    hard_ensemble_states[variant],
                    ensemble,
                    y,
                    x,
                    ensemble_stats,
                )
                if per_batch:
                    batch_ensemble_state = new_evaluation_state()
                    update_evaluation_state(
                        batch_ensemble_state,
                        ensemble,
                        y,
                        x,
                        ensemble_stats,
                    )
                    per_batch_variants[variant]["hard_ensemble"].append(
                        state_record(batch_ensemble_state)
                    )
                hard_ensemble_batches[variant] += 1
            if args.max_batches and expected_batches >= args.max_batches:
                break

    result: dict[str, object] = {
        "seed": args.seed,
        "evaluation_role": getattr(args, "evaluation_role", "validation"),
        "validation_start": args.validation_start,
        "validation_end": args.validation_end,
        "samples": samples,
        "batches": expected_batches,
        "last_target_time": last_target_time,
        "variants": {},
    }
    for variant, item in runs.items():
        entry: dict[str, object] = {
            "output": str(item["output"]),
            "config": item["config"],
            "gate_mode": str(VARIANT_SPECS[variant]["gate_mode"]),
            "expected": evaluation_metrics(
                expected_states[variant], expected_batches
            ),
        }
        if variant in STOCHASTIC_VARIANTS and not bool(
            getattr(args, "expected_only", False)
        ):
            entry["hard_single"] = evaluation_metrics(
                hard_single_states[variant],
                hard_single_samples[variant],
            )
            entry["hard_ensemble"] = evaluation_metrics(
                hard_ensemble_states[variant],
                hard_ensemble_batches[variant],
            )
            entry["hard_retention_defined_as"] = "posterior mean per sample"
        else:
            entry["hard_single"] = None
            entry["hard_ensemble"] = None
        result["variants"][variant] = entry
    if per_batch:
        result["per_batch"] = {
            "targets": target_records,
            "variants": per_batch_variants,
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
        help="Use an already complete compact cache and skip Earthdata login.",
    )
    item.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(VARIANT_SPECS),
        default=list(BASELINE_VARIANTS),
    )
    item.add_argument("--seed", type=int, default=20261123)
    item.add_argument("--samples", type=int, default=4)
    item.add_argument("--batch-size", type=int, default=2)
    item.add_argument("--max-batches", type=int, default=0)
    item.add_argument("--per-batch", action="store_true")
    item.add_argument(
        "--expected-only",
        action="store_true",
        help="Evaluate only the expected gate and skip hard sampling; useful for 5-seed expected-mode comparisons.",
    )
    item.add_argument("--validation-start", default="2022-01-01")
    item.add_argument("--validation-end", default="2022-12-31")
    item.add_argument(
        "--evaluation-role",
        default="validation",
        help="Free-form label stored in the result, e.g. validation or final_test.",
    )
    item.add_argument("--output")
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    result = evaluate(args)
    output = (
        Path(args.output)
        if args.output
        else Path(args.output_root).resolve()
        / f"mechanism_evaluation_seed_{args.seed}_k{args.samples}.json"
    )
    atomic_json_save(result, output)
    print(json.dumps({"output": str(output), "batches": result["batches"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
