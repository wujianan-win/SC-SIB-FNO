"""Paired significance, effect sizes, and Holm correction for 2024/2025 tests."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "outputs" / "improved_v2_analysis"
FINAL = "scsib_std_static_prior_topk"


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


def analyze_year(summary_path: Path, label: str) -> dict:
    if not summary_path.exists():
        return {"available": False, "path": str(summary_path)}
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    records = data["records"]
    final = {int(r["seed"]): float(r["nrmse"]) for r in records[FINAL]}
    seeds = sorted(final)
    out = {}
    raw_p = []
    variants = []
    for variant, rows in records.items():
        if variant == FINAL:
            continue
        values = {int(r["seed"]): float(r["nrmse"]) for r in rows}
        diffs = [values[s] - final[s] for s in seeds]
        mean_diff = statistics.mean(diffs)
        sd_diff = statistics.stdev(diffs)
        t_stat, p_value = stats.ttest_rel([values[s] for s in seeds], [final[s] for s in seeds])
        cohen_dz = mean_diff / sd_diff if sd_diff > 0 else float("nan")
        half = stats.t.ppf(0.975, len(seeds) - 1) * sd_diff / math.sqrt(len(seeds))
        out[variant] = {
            "control_minus_final_mean": mean_diff,
            "ci95_t": [mean_diff - half, mean_diff + half],
            "paired_t": float(t_stat),
            "p_two_sided": float(p_value),
            "cohen_dz": cohen_dz,
        }
        raw_p.append(float(p_value))
        variants.append(variant)
    adjusted = holm(raw_p)
    for variant, p_adj in zip(variants, adjusted):
        out[variant]["p_holm_8"] = p_adj
    return {
        "available": True,
        "label": label,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "comparisons": out,
    }


def main() -> int:
    output = {
        "family": "all non-final variants vs final top-k, within each test year",
        "note": "Holm correction is within year across all non-final variants; paired t-test across 5 seeds; Cohen dz on paired differences.",
        "2024": analyze_year(ANA / "five_seed_final_test_2024_extended_summary.json", "2024 final test + posthoc arms"),
        "2025": analyze_year(ANA / "five_seed_final_test_2025_summary.json", "2025 final test"),
        "test_2023_used": False,
    }
    out = ANA / "external_test_significance_2024_2025.json"
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
