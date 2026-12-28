"""Aggregate 12-seed gate entropy, context sensitivity, and prior stability."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "outputs" / "improved_v2_analysis"
SEEDS = list(range(20261123, 20261135))
VARIANT = "scsib_std_static_prior"
METRICS = (
    "kl_posterior_prior",
    "mask_agreement",
    "posterior_uncertain_fraction",
    "prior_uncertain_fraction",
    "posterior_threshold_retention",
    "prior_threshold_retention",
    "posterior_entropy_nats",
    "hard_sample_threshold_agreement",
    "hard_sample_prior_agreement",
    "hard_sample_retention",
)


def mean_sd(vals: list[float]) -> dict:
    return {"mean": statistics.mean(vals), "sd": statistics.stdev(vals), "n": len(vals)}


def main() -> int:
    per_seed = []
    entropy_profiles = []
    posterior_profiles = []
    for seed in SEEDS:
        data = json.loads((ANA / f"mechanism_gate_diagnostics_12seed_seed_{seed}.json").read_text(encoding="utf-8"))
        item = data["variants"][VARIANT]
        aggregate = item["aggregate"]
        cross = item["cross_batch_gate_change"]
        per_seed.append({
            "seed": seed,
            "aggregate": aggregate,
            "cross_batch_gate_change": cross,
            "context_prior_sensitive": bool(
                float(cross.get("prior_probability_abs_difference", 0.0)) > 0.0
            ),
        })
        # Per-batch block-averaged prior uncertainty and posterior entropy
        # profiles (same batches across seeds).  The diagnostic stores prior
        # uncertainty per block rather than prior entropy; the aggregate prior
        # entropy is used separately.
        prior_batch = []
        posterior_batch = []
        for batch in item.get("per_batch", []):
            blocks = batch.get("blocks", [])
            prior_batch.append(
                statistics.mean(float(b.get("prior_uncertain_fraction", 0.0)) for b in blocks)
            )
            posterior_batch.append(
                statistics.mean(float(b.get("posterior_entropy_nats", 0.0)) for b in blocks)
            )
        entropy_profiles.append(prior_batch)
        posterior_profiles.append(posterior_batch)

    summary = {
        metric: mean_sd([float(row["aggregate"].get(metric, 0.0)) for row in per_seed])
        for metric in METRICS
    }
    cross_summary = {
        key: mean_sd([float(row["cross_batch_gate_change"].get(key, 0.0)) for row in per_seed])
        for key in (
            "prior_mask_change",
            "posterior_mask_change",
            "prior_probability_abs_difference",
            "posterior_probability_abs_difference",
        )
    }

    def profile_corr(profiles: list[list[float]]) -> dict:
        corrs = []
        for i in range(len(profiles)):
            for j in range(i + 1, len(profiles)):
                a = np.asarray(profiles[i], dtype=float)
                b = np.asarray(profiles[j], dtype=float)
                if a.std() > 0 and b.std() > 0:
                    corrs.append(float(np.corrcoef(a, b)[0, 1]))
        return {"mean": statistics.mean(corrs) if corrs else None, "min": min(corrs) if corrs else None, "n_pairs": len(corrs)}

    output = {
        "variant": VARIANT,
        "seeds": SEEDS,
        "n": len(SEEDS),
        "per_seed": per_seed,
        "aggregate_mean_sd": summary,
        "cross_batch_gate_change_mean_sd": cross_summary,
        "cross_seed_prior_uncertainty_profile_correlation": profile_corr(entropy_profiles),
        "cross_seed_posterior_entropy_profile_correlation": profile_corr(posterior_profiles),
        "note": "Context prior stability is assessed by cross-seed profiles of gate behavior; raw masks are not part of this aggregate.",
        "test_2023_used": False,
    }
    out = ANA / "mechanism_gate_diagnostics_12seed_summary.json"
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
