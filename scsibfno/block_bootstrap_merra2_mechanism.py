"""Paired circular time-block bootstrap for mechanism validation results.

Requires an evaluation JSON written with ``--per-batch`` (the mechanism queue
does this).  Resampling is done over contiguous blocks of validation batches
so adjacent 3-hour targets are not treated as independent observations.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from .train_merra2_v11_multimix import atomic_json_save


METRIC_PARTS = {
    "nrmse": ("squared_error", "squared_target"),
    "rmse": ("squared_error", "element_count"),
    "duexttau_nrmse": ("dust_squared_error", "dust_squared_target", 0),
    "duexttau_rmse": ("dust_squared_error", "dust_element_count", 0),
    "dusmass_nrmse": ("dust_squared_error", "dust_squared_target", 1),
    "dusmass_rmse": ("dust_squared_error", "dust_element_count", 1),
}


def metric_arrays(records: list[dict], metric: str) -> tuple[np.ndarray, np.ndarray]:
    spec = METRIC_PARTS[metric]
    sse = np.empty(len(records), dtype=np.float64)
    denominator = np.empty(len(records), dtype=np.float64)
    for index, record in enumerate(records):
        if spec[0] == "dust_squared_error":
            channel = int(spec[2])
            sse[index] = float(record["dust_squared_error"][channel])
            if spec[1] == "dust_squared_target":
                denominator[index] = float(record["dust_squared_target"][channel])
            else:
                denominator[index] = float(record["dust_element_count"])
        else:
            sse[index] = float(record[spec[0]])
            denominator[index] = float(record[spec[1]])
    return sse, denominator


def metric_from_sums(sse: np.ndarray, denominator: np.ndarray) -> float:
    total_denominator = float(denominator.sum())
    return math.sqrt(float(sse.sum()) / max(total_denominator, 1.0e-12))


def bootstrap_comparison(
    variant_records: list[dict],
    baseline_records: list[dict],
    metric: str,
    block_batches: int,
    replicates: int,
    rng: np.random.Generator,
) -> dict:
    variant_sse, variant_den = metric_arrays(variant_records, metric)
    baseline_sse, baseline_den = metric_arrays(baseline_records, metric)
    batches = len(variant_records)
    if batches != len(baseline_records):
        raise ValueError("variant and baseline validation batches do not align")
    block_batches = max(1, min(int(block_batches), batches))
    blocks = int(math.ceil(batches / block_batches))
    arange = np.arange(block_batches)
    differences = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        starts = rng.integers(0, batches, size=blocks)
        indices = (
            (starts[:, None] + arange[None, :]) % batches
        ).reshape(-1)[:batches]
        variant_metric = metric_from_sums(
            variant_sse[indices], variant_den[indices]
        )
        baseline_metric = metric_from_sums(
            baseline_sse[indices], baseline_den[indices]
        )
        differences[replicate] = variant_metric - baseline_metric
    observed = metric_from_sums(variant_sse, variant_den) - metric_from_sums(
        baseline_sse, baseline_den
    )
    return {
        "metric": metric,
        "batches": batches,
        "block_batches": block_batches,
        "blocks_per_replicate": blocks,
        "bootstrap_replicates": replicates,
        "variant_metric": metric_from_sums(variant_sse, variant_den),
        "baseline_metric": metric_from_sums(baseline_sse, baseline_den),
        "observed_difference": observed,
        "bootstrap_mean_difference": float(differences.mean()),
        "ci95_low": float(np.percentile(differences, 2.5)),
        "ci95_high": float(np.percentile(differences, 97.5)),
        "prob_variant_better": float(np.mean(differences < 0.0)),
    }


def analyze(args: argparse.Namespace) -> dict:
    evaluation = json.loads(Path(args.evaluation).read_text(encoding="utf-8"))
    per_batch = evaluation.get("per_batch")
    if not per_batch:
        raise ValueError(
            "evaluation JSON has no per_batch block; rerun with --per-batch"
        )
    targets = per_batch["targets"]
    batches = len(targets)
    variants = list(args.variants)
    rng = np.random.default_rng(args.random_seed)

    comparisons: dict[str, dict] = {}
    for variant in variants:
        comparisons[variant] = {}
        for mode in args.modes:
            variant_records = (
                per_batch["variants"].get(variant, {}).get(mode, [])
            )
            baseline_records = (
                per_batch["variants"]
                .get(args.baseline, {})
                .get(args.baseline_mode, [])
            )
            if len(variant_records) != batches or len(baseline_records) != batches:
                comparisons[variant][mode] = {
                    "status": "skipped",
                    "reason": (
                        f"variant {len(variant_records)} / baseline "
                        f"{len(baseline_records)} records for {batches} batches"
                    ),
                }
                continue
            comparisons[variant][mode] = {}
            for metric in args.metrics:
                comparisons[variant][mode][metric] = bootstrap_comparison(
                    variant_records,
                    baseline_records,
                    metric,
                    args.block_batches,
                    args.bootstrap,
                    rng,
                )
    return {
        "evaluation": str(Path(args.evaluation).resolve()),
        "seed": evaluation.get("seed"),
        "batches": batches,
        "baseline": args.baseline,
        "baseline_mode": args.baseline_mode,
        "variants": variants,
        "modes": args.modes,
        "metrics": args.metrics,
        "random_seed": args.random_seed,
        "comparisons": comparisons,
    }


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(description=__doc__)
    item.add_argument("--evaluation", required=True)
    item.add_argument(
        "--baseline", default="deterministic_topk"
    )
    item.add_argument("--baseline-mode", default="expected")
    item.add_argument(
        "--variants",
        nargs="+",
        default=["scsib", "scsib_no_context_prior"],
    )
    item.add_argument(
        "--modes",
        nargs="+",
        default=["expected", "hard_ensemble"],
    )
    item.add_argument(
        "--metrics",
        nargs="+",
        choices=tuple(METRIC_PARTS),
        default=["nrmse", "duexttau_nrmse", "dusmass_nrmse"],
    )
    item.add_argument("--block-batches", type=int, default=20)
    item.add_argument("--bootstrap", type=int, default=2000)
    item.add_argument("--random-seed", type=int, default=20261223)
    item.add_argument("--output")
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    result = analyze(args)
    output = (
        Path(args.output)
        if args.output
        else Path(args.evaluation).with_name(
            f"mechanism_block_bootstrap_seed_{result['seed']}.json"
        )
    )
    atomic_json_save(result, output)
    print(json.dumps({"output": str(output), "batches": result["batches"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
