"""Summarize the 5-seed 2024 final test with post-hoc attention/FNO/soft arms."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "outputs" / "improved_v2_analysis"
SEEDS = (20261123, 20261124, 20261125, 20261126, 20261127)
FINAL = "scsib_std_static_prior_topk"
VARIANTS = (
    FINAL,
    "scsib_std_static_prior",
    "deterministic_topk_ste_static_prior",
    "soft_expected_static_prior_topk",
    "scsib_std_no_context_prior_static_prior",
    "scsib_std",
    "fno_standard",
    "attention_unet",
    "fno",
)
T_CRITICAL_DF4 = 2.7764451051977987


def mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values), "n": len(values)}


def dust_lwrmse(value: dict, name: str) -> float:
    dust = value.get("dust", {})
    if isinstance(dust, dict) and name in dust:
        return float(dust[name]["latitude_weighted_rmse"])
    flat_key = "duexttau_lwrmse" if name == "DUEXTTAU" else "dusmass_lwrmse"
    return float(value.get(flat_key, float("nan")))


def main() -> int:
    records: dict[str, list[dict]] = {v: [] for v in VARIANTS}
    for seed in SEEDS:
        paths = [ANA / f"mechanism_final_test_2024_seed_{seed}.json"]
        posthoc = ANA / f"mechanism_final_test_2024_posthoc_seed_{seed}.json"
        if posthoc.exists():
            paths.append(posthoc)
        merged = {}
        for path in paths:
            data = json.loads(path.read_text(encoding="utf-8"))
            merged.update(data["variants"])
        for variant in VARIANTS:
            value = merged[variant]["expected"]
            records[variant].append({
                "seed": seed,
                "nrmse": float(value["nrmse"]),
                "duexttau_lwrmse": dust_lwrmse(value, "DUEXTTAU"),
                "dusmass_lwrmse": dust_lwrmse(value, "DUSMASS"),
                "skill": float(value.get("skill_vs_persistence", float("nan"))),
            })
    summary = {
        v: {
            "nrmse": mean_sd([r["nrmse"] for r in records[v]]),
            "duexttau_lwrmse": mean_sd([r["duexttau_lwrmse"] for r in records[v]]),
            "dusmass_lwrmse": mean_sd([r["dusmass_lwrmse"] for r in records[v]]),
            "skill": mean_sd([r["skill"] for r in records[v]]),
        }
        for v in VARIANTS
    }
    comparisons = {}
    for variant in VARIANTS:
        if variant == FINAL:
            continue
        diffs = [a["nrmse"] - b["nrmse"] for a, b in zip(records[variant], records[FINAL])]
        m = statistics.mean(diffs)
        sd = statistics.stdev(diffs)
        half = T_CRITICAL_DF4 * sd / math.sqrt(len(diffs))
        comparisons[variant] = {
            "control_minus_final_topk": mean_sd(diffs),
            "ci95_t": [m - half, m + half],
        }
    out_data = {
        "test_year": 2024,
        "evaluation_role": "final_test_2024 + posthoc attention/fno/soft",
        "seeds": SEEDS,
        "records": records,
        "summary": summary,
        "control_minus_final_topk": comparisons,
        "test_2023_used": False,
    }
    out = ANA / "five_seed_final_test_2024_extended_summary.json"
    out.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
