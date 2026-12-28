"""Aggregate mechanism runs across seeds without hiding which seeds exist."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

from .train_merra2_v11_multimix import atomic_json_save
from .train_merra2_mechanism import output_name


METRIC_PATHS = {
    "nrmse": ("nrmse",),
    "rmse": ("rmse",),
    "mae": ("mae",),
    "skill_vs_persistence": ("skill_vs_persistence",),
    "latitude_weighted_rmse": ("latitude_weighted_rmse",),
    "duexttau_nrmse": ("dust", "DUEXTTAU", "nrmse"),
    "duexttau_rmse": ("dust", "DUEXTTAU", "rmse"),
    "duexttau_latitude_weighted_rmse": (
        "dust",
        "DUEXTTAU",
        "latitude_weighted_rmse",
    ),
    "dusmass_nrmse": ("dust", "DUSMASS", "nrmse"),
    "dusmass_rmse": ("dust", "DUSMASS", "rmse"),
    "dusmass_latitude_weighted_rmse": (
        "dust",
        "DUSMASS",
        "latitude_weighted_rmse",
    ),
}


def metric_value(metrics: dict, path: tuple[str, ...]) -> float | None:
    value: object = metrics
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean_std(values: list[float]) -> tuple[float, float, int]:
    if not values:
        return math.nan, math.nan, 0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0, 1
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance), len(values)


def format_mean_std(aggregates: dict, variant: str, mode: str, metric: str) -> str:
    entry = aggregates.get(variant, {}).get(mode, {}).get(metric)
    if not entry or entry["n"] == 0:
        return "-"
    return f"{entry['mean']:.5f} ± {entry['std']:.5f} (n={entry['n']})"


def summarize(args: argparse.Namespace) -> dict:
    output_root = Path(args.output_root).resolve()
    records = []
    for seed in args.seeds:
        evaluation_path = (
            output_root
            / f"mechanism_evaluation_seed_{seed}_k{args.evaluation_samples}.json"
        )
        evaluation = (
            json.loads(evaluation_path.read_text(encoding="utf-8"))
            if evaluation_path.exists()
            else None
        )
        for variant in args.variants:
            summary_path = (
                output_root / output_name(variant, seed) / "validation_summary.json"
            )
            expected = None
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                history = summary.get("history") or []
                if history and "validation" in history[-1]:
                    expected = history[-1]["validation"]
            if expected is None and evaluation is not None:
                expected = (
                    evaluation.get("variants", {})
                    .get(variant, {})
                    .get("expected")
                )
            for mode, metrics in (
                ("expected", expected),
                (
                    "hard_single",
                    (
                        evaluation.get("variants", {})
                        .get(variant, {})
                        .get("hard_single")
                        if evaluation is not None
                        else None
                    ),
                ),
                (
                    "hard_ensemble",
                    (
                        evaluation.get("variants", {})
                        .get(variant, {})
                        .get("hard_ensemble")
                        if evaluation is not None
                        else None
                    ),
                ),
            ):
                if metrics is None:
                    continue
                values = {
                    metric: metric_value(metrics, path)
                    for metric, path in METRIC_PATHS.items()
                }
                records.append(
                    {
                        "seed": seed,
                        "variant": variant,
                        "mode": mode,
                        "metrics": values,
                    }
                )

    aggregates: dict[str, dict] = {}
    for variant in args.variants:
        aggregates[variant] = {}
        for mode in ("expected", "hard_single", "hard_ensemble"):
            aggregates[variant][mode] = {}
            for metric in METRIC_PATHS:
                values = [
                    record["metrics"][metric]
                    for record in records
                    if record["variant"] == variant
                    and record["mode"] == mode
                    and record["metrics"][metric] is not None
                ]
                mean, std, count = mean_std([float(value) for value in values])
                aggregates[variant][mode][metric] = {
                    "mean": mean,
                    "std": std,
                    "n": count,
                }

    table_lines = [
        "| variant | expected NRMSE | hard-single NRMSE | hard-ensemble NRMSE | "
        "DUE AOD lwRMSE | DUSMASS lwRMSE | skill vs persistence |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in args.variants:
        table_lines.append(
            "| {variant} | {expected} | {hard_single} | {hard_ensemble} | "
            "{due} | {dus} | {skill} |".format(
                variant=variant,
                expected=format_mean_std(
                    aggregates, variant, "expected", "nrmse"
                ),
                hard_single=format_mean_std(
                    aggregates, variant, "hard_single", "nrmse"
                ),
                hard_ensemble=format_mean_std(
                    aggregates, variant, "hard_ensemble", "nrmse"
                ),
                due=format_mean_std(
                    aggregates,
                    variant,
                    "expected",
                    "duexttau_latitude_weighted_rmse",
                ),
                dus=format_mean_std(
                    aggregates,
                    variant,
                    "expected",
                    "dusmass_latitude_weighted_rmse",
                ),
                skill=format_mean_std(
                    aggregates, variant, "expected", "skill_vs_persistence"
                ),
            )
        )
    return {
        "seeds": args.seeds,
        "variants": args.variants,
        "evaluation_samples": args.evaluation_samples,
        "records": records,
        "aggregates": aggregates,
        "markdown_table": "\n".join(table_lines),
    }


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(description=__doc__)
    item.add_argument("--output-root", required=True)
    item.add_argument(
        "--seeds", type=int, nargs="+", default=[20261123, 20261124, 20261125]
    )
    item.add_argument(
        "--variants",
        nargs="+",
        default=["scsib", "scsib_no_context_prior", "deterministic_topk", "fno"],
    )
    item.add_argument("--evaluation-samples", type=int, default=4)
    item.add_argument("--output")
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    result = summarize(args)
    output = (
        Path(args.output)
        if args.output
        else Path(args.output_root).resolve() / "mechanism_summary.json"
    )
    atomic_json_save(result, output)
    print(result["markdown_table"])
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
