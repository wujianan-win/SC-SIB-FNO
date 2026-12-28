"""Five-seed 2022 validation summary for the new strong baselines."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "outputs" / "improved_v2_screen"
ANA = ROOT / "outputs" / "improved_v2_analysis"
SEEDS = (20261123, 20261124, 20261125, 20261126, 20261127)
BASELINES = ("fno", "attention_unet", "fno_standard")
FINAL = "scsib_std_static_prior_topk"
T_CRITICAL_DF4 = 2.7764451051977987


def mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values), "n": len(values)}


def main() -> int:
    five = json.loads((ANA / "five_seed_validation_summary.json").read_text(encoding="utf-8"))
    final = {int(r["seed"]): float(r["nrmse"]) for r in five["records"][FINAL]}
    baselines = {}
    for variant in BASELINES:
        values = {}
        for seed in SEEDS:
            path = SCREEN / f"mechanism_{variant}_seed_{seed}_2017_2022" / "validation_summary.json"
            item = json.loads(path.read_text(encoding="utf-8"))
            values[seed] = float(item["history"][-1]["validation"]["nrmse"])
        baselines[variant] = values

    summary = {}
    for variant, values in baselines.items():
        diffs = [values[s] - final[s] for s in SEEDS]
        m = statistics.mean(diffs)
        sd = statistics.stdev(diffs)
        half = T_CRITICAL_DF4 * sd / math.sqrt(len(diffs))
        summary[variant] = {
            "nrmse": mean_sd([values[s] for s in SEEDS]),
            "control_minus_final_topk": mean_sd(diffs),
            "paired_ci95_t": [m - half, m + half],
            "relative_worse_percent": 100.0 * m / statistics.mean([final[s] for s in SEEDS]),
        }
    output = {
        "split": "2022 validation",
        "seeds": SEEDS,
        "final_method": FINAL,
        "final_nrmse": mean_sd([final[s] for s in SEEDS]),
        "baselines": summary,
        "test_2023_used": False,
        "test_2024_used_for_tuning": False,
    }
    out = ANA / "five_seed_strong_baseline_2022_summary.json"
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
