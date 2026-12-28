"""Paired significance and effect sizes for the 2024 5-seed rollout."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "outputs" / "improved_v2_screen"
ANA = ROOT / "outputs" / "improved_v2_analysis"
SEEDS = (20261123, 20261124, 20261125, 20261126, 20261127)
FINAL = "scsib_std_static_prior_topk"
CONTROLS = (
    "scsib_std_static_prior",
    "deterministic_topk_ste_static_prior",
    "soft_expected_static_prior_topk",
    "scsib_std",
    "fno_standard",
)
STEPS = ("1", "2", "4", "8")


def holm(p_values: list[float]) -> list[float]:
    n = len(p_values)
    order = sorted(range(n), key=lambda i: p_values[i])
    adjusted = [1.0] * n
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (n - rank) * p_values[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def main() -> int:
    data = {}
    for seed in SEEDS:
        path = SCREEN / f"mechanism_rollout_2024_seed_{seed}_h8.json"
        data[seed] = json.loads(path.read_text(encoding="utf-8"))
    entries = []
    for control in CONTROLS:
        for step in STEPS:
            left = [data[s]["variants"][control]["metrics_by_step"][step]["nrmse"] for s in SEEDS]
            right = [data[s]["variants"][FINAL]["metrics_by_step"][step]["nrmse"] for s in SEEDS]
            diffs = [a - b for a, b in zip(left, right)]
            mean = statistics.mean(diffs)
            sd = statistics.stdev(diffs)
            t_stat, p_value = stats.ttest_rel(left, right)
            half = stats.t.ppf(0.975, len(SEEDS) - 1) * sd / math.sqrt(len(SEEDS))
            entries.append({
                "control": control,
                "step": int(step),
                "hours": 3 * int(step),
                "mean_difference": mean,
                "sd_difference": sd,
                "ci95_t": [mean - half, mean + half],
                "paired_t": float(t_stat),
                "p_two_sided": float(p_value),
                "cohen_dz": mean / sd if sd > 0 else float("nan"),
            })
    adjusted = holm([entry["p_two_sided"] for entry in entries])
    for entry, p_adj in zip(entries, adjusted):
        entry["p_holm_20"] = p_adj
    output = {
        "validation_year": 2024,
        "seeds": SEEDS,
        "n": len(SEEDS),
        "comparisons": entries,
        "family": "5 controls x 4 horizons (3/6/12/24h) vs final topk",
    }
    out = ANA / "rollout_2024_significance.json"
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
