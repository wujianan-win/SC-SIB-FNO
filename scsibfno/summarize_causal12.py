"""Summarize the 12-seed stochastic / deterministic training controls."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "outputs" / "improved_v2_analysis"
SCREEN = ROOT / "outputs" / "improved_v2_screen"
SEEDS = list(range(20261123, 20261135))
OLD_SEEDS = set(range(20261123, 20261128))
T_CRITICAL_DF11 = 2.200985160082949


def mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values), "n": len(values)}


def t_interval(differences: list[float]) -> dict:
    m = statistics.mean(differences)
    sd = statistics.stdev(differences)
    half = T_CRITICAL_DF11 * sd / math.sqrt(len(differences))
    return {"mean": m, "ci95_t": [m - half, m + half], "n": len(differences)}


def validation_nrmse(variant: str, seed: int) -> float:
    path = SCREEN / f"mechanism_{variant}_seed_{seed}_2017_2022" / "validation_summary.json"
    return float(json.loads(path.read_text(encoding="utf-8"))["history"][-1]["validation"]["nrmse"])


def main() -> int:
    old = json.loads((ANA / "five_seed_validation_summary.json").read_text(encoding="utf-8"))
    old_final = {r["seed"]: r["nrmse"] for r in old["records"]["scsib_std_static_prior_topk"]}
    old_ste = {r["seed"]: r["nrmse"] for r in old["records"]["deterministic_topk_ste_static_prior"]}

    rows: dict[str, list[dict]] = {
        "a1_topk": [],
        "a1_expected": [],
        "ste_topk": [],
        "soft_topk": [],
        "soft_expected": [],
    }

    for seed in SEEDS:
        data = json.loads((ANA / f"mechanism_causal10_eval_seed_{seed}.json").read_text(encoding="utf-8"))
        a1_topk = old_final[seed] if seed in OLD_SEEDS else float(
            data["variants"]["scsib_std_static_prior_topk"]["expected"]["nrmse"]
        )
        ste_topk = old_ste[seed] if seed in OLD_SEEDS else float(
            data["variants"]["deterministic_topk_ste_static_prior"]["expected"]["nrmse"]
        )
        soft_topk = float(data["variants"]["soft_expected_static_prior_topk"]["expected"]["nrmse"])
        rows["a1_topk"].append({"seed": seed, "nrmse": a1_topk})
        rows["a1_expected"].append({"seed": seed, "nrmse": validation_nrmse("scsib_std_static_prior", seed)})
        rows["ste_topk"].append({"seed": seed, "nrmse": ste_topk})
        rows["soft_topk"].append({"seed": seed, "nrmse": soft_topk})
        rows["soft_expected"].append(
            {"seed": seed, "nrmse": validation_nrmse("soft_expected_static_prior", seed)}
        )

    summary = {}
    for name, values in rows.items():
        summary[name] = {"per_seed": values, "nrmse": mean_sd([r["nrmse"] for r in values])}

    comparisons = {}
    for label, left, right in (
        ("ste_minus_a1_topk", "ste_topk", "a1_topk"),
        ("ste_minus_a1_expected", "ste_topk", "a1_expected"),
        ("soft_topk_minus_a1_topk", "soft_topk", "a1_topk"),
        ("soft_expected_minus_a1_expected", "soft_expected", "a1_expected"),
        ("a1_expected_minus_a1_topk", "a1_expected", "a1_topk"),
    ):
        diffs = [a["nrmse"] - b["nrmse"] for a, b in zip(rows[left], rows[right])]
        comparisons[label] = {
            "difference_definition": f"{left} - {right}",
            "per_seed": diffs,
            **t_interval(diffs),
        }

    output = {
        "validation_year": 2022,
        "seeds": SEEDS,
        "n": len(SEEDS),
        "arms": summary,
        "paired_comparisons": comparisons,
        "test_2023_used": False,
    }
    out = ANA / "causal12_topk_summary.json"
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), "n": len(SEEDS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
