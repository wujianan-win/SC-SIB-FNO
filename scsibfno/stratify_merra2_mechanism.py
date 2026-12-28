"""Dust-event vs non-event validation metrics from per-batch evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .block_bootstrap_merra2_mechanism import metric_arrays, metric_from_sums
from .train_merra2_v11_multimix import atomic_json_save


EVENT_VARIABLES = (
    "target_duexttau_mean_raw",
    "target_dusmass_mean_raw",
)


def stratum_metrics(
    records: list[dict], metrics: Sequence[str]
) -> dict:
    if not records:
        return {"batches": 0}
    result = {"batches": len(records)}
    for metric in metrics:
        sse, denominator = metric_arrays(records, metric)
        result[metric] = metric_from_sums(sse, denominator)
    return result


def analyze(args: argparse.Namespace) -> dict:
    evaluation = json.loads(Path(args.evaluation).read_text(encoding="utf-8"))
    per_batch = evaluation.get("per_batch")
    if not per_batch:
        raise ValueError(
            "evaluation JSON has no per_batch block; rerun with --per-batch"
        )
    targets = per_batch["targets"]
    batches = len(targets)
    values = np.asarray(
        [float(target[args.event_variable]) for target in targets]
    )
    if args.threshold is not None:
        threshold = float(args.threshold)
        threshold_source = "explicit"
    else:
        threshold = float(np.quantile(values, args.event_quantile))
        threshold_source = f"quantile_{args.event_quantile:g}"
    event_mask = values > threshold
    event_indices = np.flatnonzero(event_mask)
    non_event_indices = np.flatnonzero(~event_mask)

    variants: dict[str, dict] = {}
    for variant in args.variants:
        variants[variant] = {}
        for mode in args.modes:
            records = per_batch["variants"].get(variant, {}).get(mode, [])
            if len(records) != batches:
                variants[variant][mode] = {
                    "status": "skipped",
                    "reason": f"{len(records)} records for {batches} batches",
                }
                continue
            variants[variant][mode] = {
                "event": stratum_metrics(
                    [records[i] for i in event_indices], args.metrics
                ),
                "non_event": stratum_metrics(
                    [records[i] for i in non_event_indices], args.metrics
                ),
                "all": stratum_metrics(records, args.metrics),
            }
    return {
        "evaluation": str(Path(args.evaluation).resolve()),
        "seed": evaluation.get("seed"),
        "batches": batches,
        "event_variable": args.event_variable,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "event_batches": int(len(event_indices)),
        "non_event_batches": int(len(non_event_indices)),
        "variants": variants,
    }


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(description=__doc__)
    item.add_argument("--evaluation", required=True)
    item.add_argument(
        "--event-variable",
        choices=EVENT_VARIABLES,
        default="target_duexttau_mean_raw",
    )
    item.add_argument("--event-quantile", type=float, default=0.75)
    item.add_argument("--threshold", type=float)
    item.add_argument(
        "--variants",
        nargs="+",
        default=[
            "scsib",
            "scsib_no_context_prior",
            "deterministic_topk",
            "fno",
        ],
    )
    item.add_argument(
        "--modes",
        nargs="+",
        default=["expected", "hard_ensemble"],
    )
    item.add_argument(
        "--metrics",
        nargs="+",
        default=["nrmse", "duexttau_nrmse", "dusmass_nrmse"],
    )
    item.add_argument("--output")
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    result = analyze(args)
    output = (
        Path(args.output)
        if args.output
        else Path(args.evaluation).with_name(
            f"mechanism_dust_stratified_seed_{result['seed']}.json"
        )
    )
    atomic_json_save(result, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "event_batches": result["event_batches"],
                "non_event_batches": result["non_event_batches"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
