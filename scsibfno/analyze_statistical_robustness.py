"""Post-hoc statistical robustness summary for the causal and rollout results.

Reports nominal and Holm-adjusted p-values, pre-specified primary comparisons,
and leave-one-seed-out ranges.  This is a fourth-level revision analysis, not a
replacement for the pre-specified 12-seed primary causal test.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "outputs" / "improved_v2_analysis"
SCREEN = ROOT / "outputs" / "improved_v2_screen"


def p_value(mean: float, sd: float, n: int) -> float:
    t = mean / (sd / math.sqrt(n))
    return float(2 * stats.t.sf(abs(t), n - 1))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    names = sorted(pvals, key=pvals.get)
    m = len(names)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, name in enumerate(names):
        value = min(1.0, (m - i) * pvals[name])
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def causal_summary(path: Path, n_expected: int) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    comparisons = {}
    raw = {}
    for name, item in data["paired_comparisons"].items():
        p = p_value(item["mean"], statistics.stdev(item["per_seed"]), len(item["per_seed"]))
        comparisons[name] = {
            "mean": item["mean"],
            "ci95_t": item["ci95_t"],
            "n": len(item["per_seed"]),
            "p_nominal": p,
            "primary": name == "ste_minus_a1_topk",
        }
        raw[name] = p
    adjusted = holm(raw)
    for name in comparisons:
        comparisons[name]["p_holm"] = adjusted[name]

    primary = comparisons["ste_minus_a1_topk"]
    diffs = data["paired_comparisons"]["ste_minus_a1_topk"]["per_seed"]
    loo = []
    for i in range(len(diffs)):
        subset = diffs[:i] + diffs[i + 1 :]
        m = statistics.mean(subset)
        sd = statistics.stdev(subset)
        tcrit = stats.t.ppf(0.975, len(subset) - 1)
        half = tcrit * sd / math.sqrt(len(subset))
        loo.append({"excluded_index": i, "mean": m, "ci95_t": [m - half, m + half]})
    primary["leave_one_seed_out"] = {
        "min_mean": min(x["mean"] for x in loo),
        "max_mean": max(x["mean"] for x in loo),
        "min_ci_low": min(x["ci95_t"][0] for x in loo),
        "max_ci_high": max(x["ci95_t"][1] for x in loo),
    }
    return {"n": len(diffs), "comparisons": comparisons, "leave_one_out_primary": loo}


def rollout_summary() -> dict:
    data = json.loads((ANA / "twelve_seed_rollout_summary.json").read_text(encoding="utf-8"))
    comparisons = {}
    raw = {}
    for variant, by_step in data["paired"].items():
        for step, item in by_step.items():
            name = f"{variant}@{item['hours']}h"
            p = p_value(item["control_minus_final"]["mean"], item["control_minus_final"]["sd"], item["control_minus_final"]["n"])
            comparisons[name] = {
                "variant": variant,
                "hours": item["hours"],
                "control_minus_final": item["control_minus_final"]["mean"],
                "ci95_t": item["ci95_t"],
                "n": item["control_minus_final"]["n"],
                "p_nominal": p,
            }
            raw[name] = p
    adjusted = holm(raw)
    for name in comparisons:
        comparisons[name]["p_holm"] = adjusted[name]
    # Historical 5-seed p-values for the FNO endpoint.
    old = json.loads((ANA / "five_seed_rollout_summary.json").read_text(encoding="utf-8"))
    old_fno = {}
    for step, item in old["paired"]["fno_standard"].items():
        old_fno[item["hours"]] = {
            "control_minus_final": item["control_minus_final"]["mean"],
            "ci95_t": item["ci95_t"],
            "p_nominal": p_value(item["control_minus_final"]["mean"], item["control_minus_final"]["sd"], item["control_minus_final"]["n"]),
        }
    return {"comparisons": comparisons, "five_seed_fno_reference": old_fno}


def main() -> int:
    causal10 = causal_summary(ANA / "causal10_topk_summary.json", 10)
    causal12 = causal_summary(ANA / "causal12_topk_summary.json", 12)
    rollout12 = rollout_summary()
    output = {
        "scope": {
            "causal12_primary": "ste_minus_a1_topk (pre-specified paired primary comparison)",
            "causal_family_adjustment": "Holm across all five causal contrasts",
            "rollout_family_adjustment": "Holm across all 20 variant x horizon contrasts",
            "note": "12-seed causal extension was conditional on 10-seed interval crossing; 12-seed rollout was a follow-up after 5-seed results.",
        },
        "causal10": causal10,
        "causal12": causal12,
        "rollout12": rollout12,
    }
    out = ANA / "statistical_robustness_summary.json"
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(out)
    p = causal12["comparisons"]["ste_minus_a1_topk"]
    print("causal12 primary p nominal/holm", p["p_nominal"], p["p_holm"], "loo", p["leave_one_seed_out"])
    for key in ("fno_standard@24h", "fno_standard@3h", "fno_standard@6h", "fno_standard@12h"):
        r = rollout12["comparisons"][key]
        print(key, "p", r["p_nominal"], "holm", r["p_holm"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
