"""Measure inference cost of mechanism variants on the fixed East-Asia grid.

The benchmark measures forward-only GPU latency and peak allocated memory for
the expected posterior gate (the same inference convention as the validation
summaries and rollout diagnostics).  It is a deployment-cost diagnostic, not a
new accuracy metric.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .evaluate_merra2_mechanism import load_model
from .train_merra2_scsib import context_features


def parameter_counts(model: torch.nn.Module) -> dict[str, int]:
    total = 0
    trainable = 0
    real_valued = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
        real_valued += count * (2 if parameter.is_complex() else 1)
    return {
        "parameter_tensors": total,
        "trainable_parameter_tensors": trainable,
        "real_valued_parameters": real_valued,
    }


def benchmark_variant(
    output_root: Path,
    variant: str,
    seed: int,
    batch_sizes: Sequence[int],
    repeats: int,
    warmup: int,
    device: torch.device,
) -> dict:
    output = output_root / f"mechanism_{variant}_seed_{seed}_2017_2022"
    model, checkpoint = load_model(output, device)
    model.eval()
    result: dict = {
        "variant": variant,
        "seed": seed,
        "output": str(output),
        "config": checkpoint["config"],
        "parameters": parameter_counts(model),
        "batches": {},
    }
    for batch_size in batch_sizes:
        x = torch.randn(
            batch_size, 54, 91, 129, device=device, dtype=torch.float32
        )
        times = [np.datetime64("2022-01-01T04:30")] * batch_size
        context = context_features(x, times)
        for _ in range(warmup):
            with torch.no_grad():
                model(x, context)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            model(x, context)
        torch.cuda.synchronize(device)
        peak_memory = torch.cuda.max_memory_allocated(device)
        durations = []
        with torch.no_grad():
            for _ in range(repeats):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                model(x, context)
                torch.cuda.synchronize(device)
                durations.append((time.perf_counter() - start) * 1000.0)
        durations.sort()
        result["batches"][str(batch_size)] = {
            "latency_ms_median": statistics.median(durations),
            "latency_ms_mean": statistics.mean(durations),
            "latency_ms_p95": durations[min(len(durations) - 1, int(0.95 * len(durations)))],
            "latency_ms_min": durations[0],
            "latency_ms_max": durations[-1],
            "peak_allocated_memory_gb": peak_memory / 1024**3,
            "peak_allocated_memory_mb": peak_memory / 1024**2,
            "throughput_samples_per_s": batch_size / (statistics.median(durations) / 1000.0),
        }
    return result


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(
        description="Benchmark forward latency/memory for mechanism checkpoints."
    )
    item.add_argument("--output-root", required=True)
    item.add_argument("--variants", nargs="+", required=True)
    item.add_argument("--seed", type=int, default=20261123)
    item.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2])
    item.add_argument("--repeats", type=int, default=20)
    item.add_argument("--warmup", type=int, default=5)
    item.add_argument("--output", required=True)
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("runtime benchmark requires a CUDA device")
    device = torch.device("cuda")
    output_root = Path(args.output_root).resolve()
    results = {
        "output_root": str(output_root),
        "seed": args.seed,
        "batch_sizes": list(args.batch_sizes),
        "repeats": int(args.repeats),
        "warmup": int(args.warmup),
        "device": torch.cuda.get_device_name(0),
        "variants": {},
    }
    for variant in args.variants:
        results["variants"][variant] = benchmark_variant(
            output_root,
            variant,
            args.seed,
            args.batch_sizes,
            max(int(args.repeats), 1),
            max(int(args.warmup), 0),
            device,
        )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "variants": list(results["variants"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
