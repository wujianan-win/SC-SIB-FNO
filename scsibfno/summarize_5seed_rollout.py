"""Aggregate the 5-seed 24-hour rollout summary (2022 validation)."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "outputs" / "improved_v2_screen"
SCREEN_OUT = ROOT / "outputs" / "improved_v2_analysis"
SEEDS = list(range(20261123, 20261128))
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
    data: dict[int, dict] = {}
    for seed in SEEDS:
        path = SCREEN / f"mechanism_rollout_5seed_seed_{seed}_h8.json"
        data[seed] = json.loads(path.read_text(encoding="utf-8"))

    result = {"validation_year": 2022, "seeds": SEEDS, "variants": {}, "paired": {}}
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

    out = SCREEN_OUT / "five_seed_rollout_summary.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), "seeds": SEEDS}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
