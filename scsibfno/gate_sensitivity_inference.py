"""Post-hoc inference sensitivity for gate budget and temperature.

This does not retrain models.  It changes the gate budget/temperature at
inference time for checkpoints trained under the fixed A1 protocol (budget
0.30, temperature 0.20) and evaluates a fixed 2022 validation window.  Results
are explicitly labeled as inference-time sensitivity, not training-time
sensitivity.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from .evaluate_merra2_mechanism import load_model
from .merra2_stream import MERRA2OnDemand
from .train_merra2_mechanism import output_name
from .train_merra2_scsib import TrainConfig, batches, tensor_batch
from .train_merra2_v11_multimix import (
    evaluation_metrics,
    new_evaluation_state,
    update_evaluation_state,
)


def load_with_override(
    output_root: Path,
    variant: str,
    seed: int,
    device: torch.device,
    budget: float | None,
    temperature: float | None,
):
    output = output_root / output_name(variant, seed)
    checkpoint = torch.load(output / "latest.pt", map_location=device, weights_only=False)
    config = TrainConfig(**checkpoint["config"])
    if budget is not None:
        config.budget_ratio = float(budget)
    if temperature is not None:
        config.temperature = float(temperature)
    from train_merra2_mechanism import model_for

    model = model_for(config, device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config


def evaluate_config(
    model,
    provider: MERRA2OnDemand,
    device: torch.device,
    start: str,
    end: str,
    batch_size: int,
) -> dict:
    state = new_evaluation_state()
    steps = 0
    with torch.no_grad():
        for x_np, y_np, times in batches(
            provider, start, end, batch_size, memory_only=False
        ):
            x, y, context = tensor_batch(x_np, y_np, times, device)
            prediction, stats = model(x, context)
            update_evaluation_state(state, prediction, y, x, stats)
            steps += 1
    return evaluation_metrics(state, steps)


def mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values), "n": len(values)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=str(Path(__file__).resolve().parents[1] / "outputs" / "improved_v2_screen"))
    parser.add_argument("--compact-cache-root", default=r"D:\merra2_mechanism_compact_cache")
    parser.add_argument("--validation-start", default="2022-01-01")
    parser.add_argument("--validation-end", default="2022-03-31")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261123, 20261124, 20261125, 20261126, 20261127])
    args = parser.parse_args()

    root = Path(args.output_root).resolve()
    provider = MERRA2OnDemand(Path(args.compact_cache_root))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    budgets = (0.20, 0.30, 0.40)
    temperatures = (0.10, 0.20, 0.40)

    results = {"seeds": args.seeds, "window": [args.validation_start, args.validation_end], "budget": {}, "temperature": {}, "note": "inference-time overrides after fixed-protocol training"}
    for budget in budgets:
        records = []
        for seed in args.seeds:
            model, config = load_with_override(root, "scsib_std_static_prior_topk", seed, device, budget, None)
            metrics = evaluate_config(model, provider, device, args.validation_start, args.validation_end, args.batch_size)
            records.append({"seed": seed, "nrmse": metrics["nrmse"], "skill_vs_persistence": metrics["skill_vs_persistence"]})
            del model
            torch.cuda.empty_cache()
        results["budget"][str(budget)] = {"per_seed": records, "nrmse": mean_sd([r["nrmse"] for r in records])}
    for temperature in temperatures:
        records = []
        for seed in args.seeds:
            model, config = load_with_override(root, "scsib_std_static_prior", seed, device, None, temperature)
            metrics = evaluate_config(model, provider, device, args.validation_start, args.validation_end, args.batch_size)
            records.append({"seed": seed, "nrmse": metrics["nrmse"], "skill_vs_persistence": metrics["skill_vs_persistence"]})
            del model
            torch.cuda.empty_cache()
        results["temperature"][str(temperature)] = {"per_seed": records, "nrmse": mean_sd([r["nrmse"] for r in records])}
    out = root.parent / "improved_v2_analysis" / "gate_budget_temperature_sensitivity.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

