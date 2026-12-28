"""Summarize training-time gate entropy/retention kinetics from training events."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / "outputs" / "improved_v2_screen"
ANA = ROOT / "outputs" / "improved_v2_analysis"
SEEDS = list(range(20261123, 20261135))
VARIANTS = (
    "scsib_std_static_prior",
    "deterministic_topk_ste_static_prior",
    "soft_expected_static_prior",
    "scsib_std",
    "scsib_std_no_context_prior_static_prior",
)


def mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values), "n": len(values)}


def main() -> int:
    output = {}
    for variant in VARIANTS:
        per_seed = []
        for seed in SEEDS:
            path = SCREEN / f"mechanism_{variant}_seed_{seed}_2017_2022" / "training_events.jsonl"
            if not path.exists():
                continue
            rows = []
            for line in path.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                if item.get("phase") == "train" and "mean_entropy" in item:
                    rows.append(item)
            if not rows:
                continue
            last = rows[-1]
            tail = rows[-100:]  # last 100 logged events (10x100 = 1000 steps max)
            per_seed.append({
                "seed": seed,
                "step": last["step"],
                "final_mean_entropy": float(last["mean_entropy"]),
                "final_mean_retention": float(last["mean_retention"]),
                "final_mean_kl": float(last.get("mean_kl", 0.0)),
                "tail_mean_entropy": statistics.mean(float(r["mean_entropy"]) for r in tail),
                "tail_mean_retention": statistics.mean(float(r["mean_retention"]) for r in tail),
            })
        if per_seed:
            output[variant] = {
                "per_seed": per_seed,
                "final_mean_entropy": mean_sd([r["final_mean_entropy"] for r in per_seed]),
                "final_mean_retention": mean_sd([r["final_mean_retention"] for r in per_seed]),
                "final_mean_kl": mean_sd([r["final_mean_kl"] for r in per_seed]),
                "tail_mean_entropy": mean_sd([r["tail_mean_entropy"] for r in per_seed]),
                "tail_mean_retention": mean_sd([r["tail_mean_retention"] for r in per_seed]),
            }
    out = ANA / "training_gate_kinetics_summary.json"
    out.write_text(json.dumps({"source": "training_events.jsonl final/tail gate statistics", "variants": output}, indent=2), encoding="utf-8")
    print(out)
    for variant, item in output.items():
        print(variant, "final entropy", item["final_mean_entropy"], "final retention", item["final_mean_retention"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
