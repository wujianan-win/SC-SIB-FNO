"""Aggregate the 5-seed 2024 six-variant 24h rollout."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "outputs" / "improved_v2_screen"
ANA = ROOT / "outputs" / "improved_v2_analysis"
SEEDS = (20261123, 20261124, 20261125, 20261126, 20261127)
STEPS = ("1", "2", "4", "8")
VARIANTS = (
    "scsib_std_static_prior_topk",
    "scsib_std_static_prior",
    "deterministic_topk_ste_static_prior",
    "soft_expected_static_prior_topk",
    "scsib_std",
    "fno_standard",
)
T_CRITICAL_DF4 = 2.7764451051977987


def mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values), "n": len(values)}


def main() -> int:
    data = {}
    for seed in SEEDS:
        path = SCREEN / f"mechanism_rollout_2024_seed_{seed}_h8.json"
        data[seed] = json.loads(path.read_text(encoding="utf-8"))
    result = {"validation_year": 2024, "seeds": SEEDS, "n": len(SEEDS), "variants": {}, "paired": {}}
    for variant in VARIANTS:
        result["variants"][variant] = {}
        for step in STEPS:
            vals = [data[s]["variants"][variant]["metrics_by_step"][step]["nrmse"] for s in SEEDS]
            result["variants"][variant][step] = mean_sd(vals)
    final = "scsib_std_static_prior_topk"
    for variant in VARIANTS:
        if variant == final:
            continue
        result["paired"][variant] = {}
        for step in STEPS:
            diffs = [
                data[s]["variants"][variant]["metrics_by_step"][step]["nrmse"]
                - data[s]["variants"][final]["metrics_by_step"][step]["nrmse"]
                for s in SEEDS
            ]
            m = statistics.mean(diffs)
            sd = statistics.stdev(diffs)
            half = T_CRITICAL_DF4 * sd / math.sqrt(len(SEEDS))
            result["paired"][variant][step] = {
                "control_minus_final": mean_sd(diffs),
                "ci95_t": [m - half, m + half],
                "hours": 3 * int(step),
            }
    out = ANA / "five_seed_rollout_2024_summary.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
