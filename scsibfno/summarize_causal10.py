"""Summarize the 10-seed stochastic / deterministic training controls.

The top-k inference arms are evaluated per seed with
``evaluate_merra2_mechanism.py`` after building the deployment checkpoints.
Seeds 20261123-20261127 reuse their already-validated top-k evaluations from
``five_seed_validation_summary.json``; seeds 20261128-20261132 come from
``mechanism_causal10_eval_seed_<seed>.json``.  Soft top-k uses the new
``mechanism_causal10_eval_seed_<seed>.json`` files for all seeds.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "outputs" / "improved_v2_analysis"
SCREEN = ROOT / "outputs" / "improved_v2_screen"
SEEDS = list(range(20261123, 20261133))
OLD_SEEDS = set(range(20261123, 20261128))
T_CRITICAL_DF9 = 2.2621571627409915


def mean_sd(values: list[float]) -> dict:
    return {
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values),
        "n": len(values),
    }


def t_interval(differences: list[float]) -> dict:
    m = statistics.mean(differences)
    sd = statistics.stdev(differences)
    n = len(differences)
    # scipy is not needed for the fixed 10-seed comparison.
    tcrit = T_CRITICAL_DF9 if n == 10 else 2.0
    half = tcrit * sd / math.sqrt(n)
    return {"mean": m, "ci95_t": [m - half, m + half], "n": n}


def expected_metric(path: Path, variant: str, metric: str) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["variants"][variant]["expected"][metric])


def validation_nrmse(variant: str, seed: int) -> float:
    path = SCREEN / f"mechanism_{variant}_seed_{seed}_2017_2022" / "validation_summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["history"][-1]["validation"]["nrmse"])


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
        new_eval = ANA / f"mechanism_causal10_eval_seed_{seed}.json"
        data = json.loads(new_eval.read_text(encoding="utf-8"))
        a1_topk = old_final[seed] if seed in OLD_SEEDS else float(
            data["variants"]["scsib_std_static_prior_topk"]["expected"]["nrmse"]
        )
        ste_topk = old_ste[seed] if seed in OLD_SEEDS else float(
            data["variants"]["deterministic_topk_ste_static_prior"]["expected"]["nrmse"]
        )
        soft_topk = float(
            data["variants"]["soft_expected_static_prior_topk"]["expected"]["nrmse"]
        )
        rows["a1_topk"].append({"seed": seed, "nrmse": a1_topk})
        rows["a1_expected"].append({"seed": seed, "nrmse": validation_nrmse("scsib_std_static_prior", seed)})
        rows["ste_topk"].append({"seed": seed, "nrmse": ste_topk})
        rows["soft_topk"].append({"seed": seed, "nrmse": soft_topk})
        rows["soft_expected"].append(
            {"seed": seed, "nrmse": validation_nrmse("soft_expected_static_prior", seed)}
        )

    summary = {}
    for name, values in rows.items():
        summary[name] = {
            "per_seed": values,
            "nrmse": mean_sd([r["nrmse"] for r in values]),
        }

    comparisons = {}
    for label, left, right in (
        ("ste_minus_a1_topk", "ste_topk", "a1_topk"),
        ("ste_minus_a1_expected", "ste_topk", "a1_expected"),
        ("soft_topk_minus_a1_topk", "soft_topk", "a1_topk"),
        ("soft_expected_minus_a1_expected", "soft_expected", "a1_expected"),
        ("a1_expected_minus_a1_topk", "a1_expected", "a1_topk"),
    ):
        diffs = [
            a["nrmse"] - b["nrmse"]
            for a, b in zip(rows[left], rows[right])
        ]
        comparisons[label] = {
            "difference_definition": f"{left} - {right}",
            "per_seed": diffs,
            **t_interval(diffs),
        }

    output = {
        "validation_year": 2022,
        "seeds": SEEDS,
        "n": len(SEEDS),
        "mode": "expected/top-k as specified by each arm",
        "arms": summary,
        "paired_comparisons": comparisons,
        "test_2023_used": False,
    }
    out = ANA / "causal10_topk_summary.json"
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), "n": len(SEEDS), "means": {k: v["nrmse"] for k, v in summary.items()}, "comparisons": {k: v["ci95_t"] for k, v in comparisons.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
