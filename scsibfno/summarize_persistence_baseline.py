"""Derive the persistence baseline NRMSE from the recorded skill values.

For every evaluation state, skill_vs_persistence = 1 - SE_model / SE_persistence.
Since the NRMSE normalizer is shared by model and persistence, the persistence
NRMSE is model_NRMSE / sqrt(1 - skill_vs_persistence).
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "outputs" / "improved_v2_analysis"


def persistence_for(records: list[dict]) -> list[float]:
    out = []
    for row in records:
        denom = 1.0 - float(row["skill"])
        out.append(float(row["nrmse"]) / math.sqrt(max(denom, 1.0e-12)))
    return out


def main() -> int:
    five = json.loads((ANA / "five_seed_validation_summary.json").read_text(encoding="utf-8"))
    final_2022 = five["records"]["scsib_std_static_prior_topk"]
    final_2022_p = persistence_for(final_2022)
    # Cross-check that persistence is independent of the evaluated variant.
    consistency = {}
    for variant, records in five["records"].items():
        values = persistence_for(records)
        consistency[variant] = max(abs(a - b) for a, b in zip(values, final_2022_p))

    four = json.loads((ANA / "five_seed_final_test_2024_summary.json").read_text(encoding="utf-8"))
    final_2024 = four["records"]["scsib_std_static_prior_topk"]
    final_2024_p = persistence_for(final_2024)

    # 2025 if the final test has been generated.
    five_2025_path = ANA / "five_seed_final_test_2025_summary.json"
    final_2025_p = None
    if five_2025_path.exists():
        five_2025 = json.loads(five_2025_path.read_text(encoding="utf-8"))
        final_2025_p = persistence_for(five_2025["records"]["scsib_std_static_prior_topk"])

    output = {
        "derivation": "persistence_nrmse = model_nrmse / sqrt(1 - skill_vs_persistence)",
        "validation_2022": {
            "per_seed": final_2022_p,
            "mean": statistics.mean(final_2022_p),
            "sd": statistics.stdev(final_2022_p),
            "cross_variant_max_abs_diff": consistency,
        },
        "final_test_2024": {
            "per_seed": final_2024_p,
            "mean": statistics.mean(final_2024_p),
            "sd": statistics.stdev(final_2024_p),
        },
        "final_test_2025": None if final_2025_p is None else {
            "per_seed": final_2025_p,
            "mean": statistics.mean(final_2025_p),
            "sd": statistics.stdev(final_2025_p),
        },
    }
    out = ANA / "persistence_baseline_summary.json"
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(out)
    print("2022", output["validation_2022"]["mean"], output["validation_2022"]["sd"])
    print("2024", output["final_test_2024"]["mean"], output["final_test_2024"]["sd"])
    print("consistency", consistency)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
