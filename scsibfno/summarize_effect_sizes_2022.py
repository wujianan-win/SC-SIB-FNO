"""Paired effect sizes (Cohen dz) for the 12-seed 2022 mechanism results."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "outputs" / "improved_v2_analysis"


def magnitude(dz: float) -> str:
    a = abs(dz)
    if a < 0.2:
        return "negligible"
    if a < 0.5:
        return "small"
    if a < 0.8:
        return "medium"
    return "large"


def main() -> int:
    causal = json.loads((ANA / "causal12_topk_summary.json").read_text(encoding="utf-8"))
    arm_arrays = {
        name: {int(r["seed"]): float(r["nrmse"]) for r in item["per_seed"]}
        for name, item in causal["arms"].items()
    }
    causal_pairs = {
        "ste_topk_minus_a1_topk": ("ste_topk", "a1_topk"),
        "ste_topk_minus_a1_expected": ("ste_topk", "a1_expected"),
        "soft_topk_minus_a1_topk": ("soft_topk", "a1_topk"),
        "soft_expected_minus_a1_expected": ("soft_expected", "a1_expected"),
        "a1_expected_minus_a1_topk": ("a1_expected", "a1_topk"),
    }
    causal_out = {}
    for name, (left, right) in causal_pairs.items():
        diffs = [arm_arrays[left][s] - arm_arrays[right][s] for s in sorted(arm_arrays[left])]
        mean = statistics.mean(diffs)
        sd = statistics.stdev(diffs)
        dz = mean / sd
        causal_out[name] = {"mean_difference": mean, "sd_difference": sd, "cohen_dz": dz, "magnitude": magnitude(dz), "n": len(diffs)}

    rollout = json.loads((ANA / "twelve_seed_rollout_summary.json").read_text(encoding="utf-8"))
    rollout_out = {}
    for variant, item in rollout["paired"].items():
        rollout_out[variant] = {}
        for step, entry in item.items():
            mean = float(entry["control_minus_final"]["mean"])
            sd = float(entry["control_minus_final"]["sd"])
            dz = mean / sd if sd > 0 else float("nan")
            rollout_out[variant][step] = {
                "hours": int(entry["hours"]),
                "control_minus_final_mean": mean,
                "cohen_dz": dz,
                "magnitude": magnitude(dz),
            }

    output = {"causal12": causal_out, "rollout12": rollout_out}
    out = ANA / "effect_sizes_2022_primary.json"
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
