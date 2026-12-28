"""Train multiple V1.1 dust mixtures from one shared MERRA-2 stream.

Each mixture owns an independent model, optimizer, loss and checkpoint.  Only
the remote input batch is shared, so the statistical experiment count is not
reduced while repeated NASA downloads are avoided.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from .merra2_stream import MERRA2OnDemand
from .train_merra2_scsib import (
    DUST_CHANNELS,
    SCSIBFNO,
    TrainConfig,
    batches,
    save_checkpoint,
    seed_everything,
    spectral_amplitude_loss,
    tensor_batch,
    v11_dust_aware_combined_mse,
)


def mix_tag(value: float) -> str:
    return f"{int(round(100.0 * value)):03d}"


def output_name(value: float, seed: int) -> str:
    return f"merra2_scsib_v11_mix_{mix_tag(value)}_seed_{seed}_2017_2022"


def atomic_torch_save(payload: dict, path: Path) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, partial)
    os.replace(partial, path)


def atomic_json_save(payload: dict, path: Path) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(partial, path)


def model_for(config: TrainConfig, device: torch.device) -> SCSIBFNO:
    return SCSIBFNO(
        width=config.width,
        depth=config.depth,
        modes_y=config.modes_y,
        modes_x=config.modes_x,
        context_rank=config.context_rank,
        budget_ratio=config.budget_ratio,
        temperature=config.temperature,
        use_context_prior=True,
        gate_mode="stochastic",
        use_context_in_lift=True,
        dropout=config.dropout,
        standardize_gate_logits=getattr(
            config, "standardize_gate_logits", False
        ),
        use_energy_update=getattr(config, "use_energy_update", True),
    ).to(device)


def new_evaluation_state() -> dict:
    return {
        "squared_error": 0.0,
        "squared_target": 0.0,
        "absolute_error": 0.0,
        "persistence_squared_error": 0.0,
        "latitude_squared_error": 0.0,
        "dust_squared_error": [0.0, 0.0],
        "dust_squared_target": [0.0, 0.0],
        "dust_absolute_error": [0.0, 0.0],
        "dust_latitude_squared_error": [0.0, 0.0],
        "dust_element_count": 0,
        "element_count": 0,
        "retention": 0.0,
        "kl": 0.0,
    }


def update_evaluation_state(
    state: dict,
    prediction: Tensor,
    target: Tensor,
    inputs: Tensor,
    stats: dict[str, Tensor],
) -> None:
    difference = prediction - target
    state["squared_error"] += float(difference.square().sum())
    state["squared_target"] += float(target.square().sum())
    state["absolute_error"] += float(difference.abs().sum())
    state["persistence_squared_error"] += float(
        (inputs - target).square().sum()
    )
    latitudes = torch.linspace(
        15.0,
        60.0,
        target.shape[-2],
        device=target.device,
        dtype=target.dtype,
    )
    area = torch.cos(torch.deg2rad(latitudes)).clamp_min(1.0e-6)
    area = area / area.mean()
    state["latitude_squared_error"] += float(
        (difference.square() * area[None, None, :, None]).sum()
    )
    dust_difference = difference[:, list(DUST_CHANNELS)]
    dust_target = target[:, list(DUST_CHANNELS)]
    dust_squared = dust_difference.square().sum(dim=(0, 2, 3))
    dust_target_squared = dust_target.square().sum(dim=(0, 2, 3))
    dust_absolute = dust_difference.abs().sum(dim=(0, 2, 3))
    dust_latitude = (
        dust_difference.square() * area[None, None, :, None]
    ).sum(dim=(0, 2, 3))
    for index in range(2):
        state["dust_squared_error"][index] += float(dust_squared[index])
        state["dust_squared_target"][index] += float(
            dust_target_squared[index]
        )
        state["dust_absolute_error"][index] += float(dust_absolute[index])
        state["dust_latitude_squared_error"][index] += float(
            dust_latitude[index]
        )
    state["dust_element_count"] += int(
        target.shape[0] * target.shape[-2] * target.shape[-1]
    )
    state["element_count"] += target.numel()
    state["retention"] += float(stats["retention"])
    state["kl"] += float(stats["kl"])


def evaluation_metrics(state: dict, steps: int) -> dict:
    element_count = max(int(state["element_count"]), 1)
    dust_count = max(int(state["dust_element_count"]), 1)
    metrics: dict[str, object] = {
        "nrmse": math.sqrt(
            state["squared_error"] / max(state["squared_target"], 1.0e-12)
        ),
        "rmse": math.sqrt(state["squared_error"] / element_count),
        "latitude_weighted_rmse": math.sqrt(
            state["latitude_squared_error"] / element_count
        ),
        "mae": state["absolute_error"] / element_count,
        "skill_vs_persistence": 1.0
        - state["squared_error"]
        / max(state["persistence_squared_error"], 1.0e-12),
        "retention": state["retention"] / max(steps, 1),
        "kl": state["kl"] / max(steps, 1),
        "steps": steps,
    }
    metrics["dust"] = {
        name: {
            "nrmse": math.sqrt(
                state["dust_squared_error"][index]
                / max(state["dust_squared_target"][index], 1.0e-12)
            ),
            "rmse": math.sqrt(
                state["dust_squared_error"][index] / dust_count
            ),
            "latitude_weighted_rmse": math.sqrt(
                state["dust_latitude_squared_error"][index] / dust_count
            ),
            "mae": state["dust_absolute_error"][index] / dust_count,
        }
        for index, name in enumerate(("DUEXTTAU", "DUSMASS"))
    }
    return metrics


def build_config(args: argparse.Namespace, mix: float, output: Path) -> TrainConfig:
    return TrainConfig(
        output_dir=str(output),
        train_start=args.train_start,
        train_end=args.train_end,
        validation_start=args.validation_start,
        validation_end=args.validation_end,
        test_start=args.test_start,
        test_end=args.test_end,
        epochs=1,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        beta_kl=args.beta_kl,
        beta_spectral=args.beta_spectral,
        objective="v1_1_dust",
        dust_mix=mix,
        seed=args.seed,
        variant="scsib",
        width=args.width,
        depth=args.depth,
        modes_y=args.modes_y,
        modes_x=args.modes_x,
        context_rank=args.context_rank,
        budget_ratio=args.budget_ratio,
        temperature=args.temperature,
        dropout=args.dropout,
        checkpoint_every_steps=args.checkpoint_every_steps,
        resume=args.resume,
        skip_test=True,
    )


def save_group_checkpoint(
    path: Path,
    phase: str,
    step: int,
    last_target_time: str,
    runs: dict[str, dict],
    train_totals: dict[str, dict],
) -> None:
    atomic_torch_save(
        {
            "phase": phase,
            "step": step,
            "last_target_time": last_target_time,
            "models": {
                key: item["model"].state_dict() for key, item in runs.items()
            },
            "optimizers": {
                key: item["optimizer"].state_dict()
                for key, item in runs.items()
            },
            "cpu_rng_states": {
                key: item["cpu_rng_state"] for key, item in runs.items()
            },
            "cuda_rng_states": {
                key: item["cuda_rng_states"] for key, item in runs.items()
            },
            "configs": {
                key: asdict(item["config"]) for key, item in runs.items()
            },
            "train_totals": train_totals,
        },
        path,
    )


def run(args: argparse.Namespace) -> dict:
    output_root = Path(args.output_root).resolve()
    group_dir = Path(args.group_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    group_dir.mkdir(parents=True, exist_ok=True)
    mixes = tuple(sorted(set(float(value) for value in args.mixes)))
    if not mixes or any(not 0.0 <= value <= 1.0 for value in mixes):
        raise ValueError("mixes must contain values in [0, 1]")

    outputs = {
        mix_tag(mix): output_root / output_name(mix, args.seed)
        for mix in mixes
    }
    for output in outputs.values():
        output.mkdir(parents=True, exist_ok=True)
    if all((output / "validation_summary.json").exists() for output in outputs.values()):
        return {"status": "already_complete", "outputs": [str(p) for p in outputs.values()]}

    provider = MERRA2OnDemand(group_dir / "no_raw_data_cache")
    if os.environ.get("EARTHDATA_TOKEN") or (
        os.environ.get("EARTHDATA_USERNAME")
        and os.environ.get("EARTHDATA_PASSWORD")
    ):
        login_strategy = "environment"
    else:
        login_strategy = "netrc"
    provider.authenticate(strategy=login_strategy)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    configs = {
        key: build_config(args, mix, outputs[key])
        for mix, key in ((mix, mix_tag(mix)) for mix in mixes)
    }
    seed_everything(args.seed)
    template = model_for(next(iter(configs.values())), device)
    template_state = copy.deepcopy(template.state_dict())
    independent_cpu_rng_state = torch.get_rng_state().clone()
    independent_cuda_rng_states = (
        [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else []
    )
    del template
    runs: dict[str, dict] = {}
    for key, config in configs.items():
        model = model_for(config, device)
        model.load_state_dict(template_state)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        runs[key] = {
            "model": model,
            "optimizer": optimizer,
            "config": config,
            # Each model advances a private RNG trajectory.  Restoring the
            # private state before its forward pass makes shared-stream runs
            # statistically equivalent to independent seeded processes.
            "cpu_rng_state": independent_cpu_rng_state.clone(),
            "cuda_rng_states": [
                state.clone() for state in independent_cuda_rng_states
            ],
        }
    del template_state

    total_keys = (
        "loss",
        "mse",
        "global_mse",
        "dust_mse",
        "spectral",
        "kl",
        "retention",
    )
    train_totals = {
        key: {metric: 0.0 for metric in total_keys} for key in runs
    }
    step = 0
    last_target_time = ""
    phase = "train"
    checkpoint_path = group_dir / "group_progress.pt"
    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        if set(checkpoint["models"]) != set(runs):
            raise RuntimeError("group checkpoint mixture set does not match")
        phase = str(checkpoint["phase"])
        step = int(checkpoint["step"])
        last_target_time = str(checkpoint["last_target_time"])
        train_totals = checkpoint["train_totals"]
        for key, item in runs.items():
            item["model"].load_state_dict(checkpoint["models"][key])
            item["optimizer"].load_state_dict(checkpoint["optimizers"][key])
            # ``map_location=device`` also moves serialized RNG tensors.  Both
            # PyTorch RNG restoration APIs require CPU ByteTensor states even
            # when the generator itself belongs to CUDA.
            item["cpu_rng_state"] = checkpoint["cpu_rng_states"][key].cpu()
            item["cuda_rng_states"] = [
                state.cpu() for state in checkpoint["cuda_rng_states"][key]
            ]
        print(
            json.dumps(
                {
                    "phase": "resume_group",
                    "saved_phase": phase,
                    "step": step,
                    "last_target_time": last_target_time,
                }
            ),
            flush=True,
        )

    if phase == "train":
        for item in runs.values():
            item["model"].train()
        resume_start = args.train_start
        start_after_time = None
        if step:
            start_after_time = np.datetime64(last_target_time)
            resume_start = str(start_after_time.astype("datetime64[D]"))
        started = time.perf_counter()
        resumed_from_step = step
        for x_np, y_np, times in batches(
            provider,
            resume_start,
            args.train_end,
            args.batch_size,
            start_after_time=start_after_time,
        ):
            x, y, context = tensor_batch(x_np, y_np, times, device)
            next_step = step + 1
            for key, item in runs.items():
                torch.set_rng_state(item["cpu_rng_state"])
                if torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(item["cuda_rng_states"])
                optimizer = item["optimizer"]
                model = item["model"]
                config = item["config"]
                optimizer.zero_grad(set_to_none=True)
                prediction, stats = model(x, context)
                mse, global_mse, dust_mse = v11_dust_aware_combined_mse(
                    prediction, y, dust_mix=config.dust_mix
                )
                spectral = spectral_amplitude_loss(prediction, y)
                loss = (
                    mse
                    + config.beta_spectral * spectral
                    + config.beta_kl * stats["kl"]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                item["cpu_rng_state"] = torch.get_rng_state().clone()
                if torch.cuda.is_available():
                    item["cuda_rng_states"] = [
                        state.clone() for state in torch.cuda.get_rng_state_all()
                    ]
                values = {
                    "loss": loss,
                    "mse": mse,
                    "global_mse": global_mse,
                    "dust_mse": dust_mse,
                    "spectral": spectral,
                    "kl": stats["kl"],
                    "retention": stats["retention"],
                }
                for metric, value in values.items():
                    train_totals[key][metric] += float(value.detach())
            step = next_step
            last_target_time = str(times[-1])
            if step % 10 == 0:
                for key, item in runs.items():
                    event = {
                        "phase": "train",
                        "epoch": 1,
                        "step": step,
                        "resumed_from_step": resumed_from_step,
                        "shared_stream": True,
                        "segment_loss": train_totals[key]["loss"] / step,
                        "segment_global_mse": train_totals[key]["global_mse"] / step,
                        "segment_dust_mse": train_totals[key]["dust_mse"] / step,
                        "segment_retention": train_totals[key]["retention"] / step,
                        "elapsed_s": round(time.perf_counter() - started, 1),
                        "last_target_time": last_target_time,
                    }
                    print(json.dumps({"mix": key, **event}), flush=True)
                    with (
                        Path(item["config"].output_dir) / "training_events.jsonl"
                    ).open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(event) + "\n")
            if step % args.checkpoint_every_steps == 0:
                save_group_checkpoint(
                    checkpoint_path,
                    "train",
                    step,
                    last_target_time,
                    runs,
                    train_totals,
                )
            if args.max_train_steps and step >= args.max_train_steps:
                break
        if not step:
            raise RuntimeError("shared training stream produced no batches")
        phase = "train_complete"
        save_group_checkpoint(
            checkpoint_path,
            phase,
            step,
            last_target_time,
            runs,
            train_totals,
        )

    train_metrics = {
        key: {
            metric: value / max(step, 1)
            for metric, value in train_totals[key].items()
        }
        | {
            "steps": step,
            "steps_this_run": step,
            "resumed_from_step": 0,
            "shared_stream": True,
        }
        for key in runs
    }

    validation_progress = group_dir / "validation_progress.json"
    validation_states = {key: new_evaluation_state() for key in runs}
    validation_steps = 0
    validation_last_time = ""
    if args.resume and validation_progress.exists():
        progress = json.loads(validation_progress.read_text(encoding="utf-8"))
        validation_states = progress["states"]
        validation_steps = int(progress["steps"])
        validation_last_time = str(progress["last_target_time"])
    for item in runs.values():
        item["model"].eval()
    validation_start = args.validation_start
    validation_after = None
    if validation_steps:
        validation_after = np.datetime64(validation_last_time)
        validation_start = str(validation_after.astype("datetime64[D]"))
    validation_started = time.perf_counter()
    with torch.no_grad():
        for x_np, y_np, times in batches(
            provider,
            validation_start,
            args.validation_end,
            args.batch_size,
            start_after_time=validation_after,
        ):
            x, y, context = tensor_batch(x_np, y_np, times, device)
            for key, item in runs.items():
                prediction, stats = item["model"](x, context)
                update_evaluation_state(
                    validation_states[key], prediction, y, x, stats
                )
            validation_steps += 1
            validation_last_time = str(times[-1])
            if validation_steps % 10 == 0:
                for key, item in runs.items():
                    metrics = evaluation_metrics(
                        validation_states[key], validation_steps
                    )
                    event = {
                        "phase": "validation",
                        "step": validation_steps,
                        "nrmse_so_far": metrics["nrmse"],
                        "retention_so_far": metrics["retention"],
                        "shared_stream": True,
                        "elapsed_s": round(
                            time.perf_counter() - validation_started, 1
                        ),
                        "last_target_time": validation_last_time,
                    }
                    with (
                        Path(item["config"].output_dir)
                        / "validation_events.jsonl"
                    ).open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(event) + "\n")
            if validation_steps % args.checkpoint_every_steps == 0:
                atomic_json_save(
                    {
                        "phase": "validation",
                        "steps": validation_steps,
                        "last_target_time": validation_last_time,
                        "states": validation_states,
                    },
                    validation_progress,
                )
            if args.max_eval_steps and validation_steps >= args.max_eval_steps:
                break
    if not validation_steps:
        raise RuntimeError("shared validation stream produced no batches")

    summaries = {}
    for key, item in runs.items():
        validation = evaluation_metrics(validation_states[key], validation_steps)
        history = [
            {
                "epoch": 1,
                "train": train_metrics[key],
                "validation": validation,
            }
        ]
        output = Path(item["config"].output_dir)
        save_checkpoint(
            output / "latest.pt",
            item["model"],
            item["optimizer"],
            item["config"],
            history,
        )
        summary = {
            "device": str(device),
            "raw_data_saved_locally": False,
            "shared_data_stream": True,
            "config": asdict(item["config"]),
            "history": history,
            "test": None,
            "status": "validation_complete_test_not_run",
        }
        atomic_json_save(summary, output / "validation_summary.json")
        summaries[key] = summary
    validation_progress.unlink(missing_ok=True)
    atomic_json_save(
        {
            "status": "complete",
            "seed": args.seed,
            "mixes": list(mixes),
            "outputs": [str(path) for path in outputs.values()],
        },
        group_dir / "group_complete.json",
    )
    return summaries


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(description=__doc__)
    item.add_argument("--output-root", required=True)
    item.add_argument("--group-dir", required=True)
    item.add_argument("--mixes", type=float, nargs="+", required=True)
    item.add_argument("--seed", type=int, required=True)
    item.add_argument("--resume", action="store_true")
    item.add_argument("--batch-size", type=int, default=2)
    item.add_argument("--learning-rate", type=float, default=2.0e-4)
    item.add_argument("--weight-decay", type=float, default=1.0e-5)
    item.add_argument("--beta-kl", type=float, default=1.0e-3)
    item.add_argument("--beta-spectral", type=float, default=5.0e-2)
    item.add_argument("--width", type=int, default=64)
    item.add_argument("--depth", type=int, default=6)
    item.add_argument("--modes-y", type=int, default=18)
    item.add_argument("--modes-x", type=int, default=24)
    item.add_argument("--context-rank", type=int, default=8)
    item.add_argument("--budget-ratio", type=float, default=0.30)
    item.add_argument("--temperature", type=float, default=0.20)
    item.add_argument("--dropout", type=float, default=0.05)
    item.add_argument("--checkpoint-every-steps", type=int, default=25)
    item.add_argument("--max-train-steps", type=int, default=0)
    item.add_argument("--max-eval-steps", type=int, default=0)
    item.add_argument("--train-start", default="2017-01-01")
    item.add_argument("--train-end", default="2021-12-31")
    item.add_argument("--validation-start", default="2022-01-01")
    item.add_argument("--validation-end", default="2022-12-31")
    item.add_argument("--test-start", default="2023-01-01")
    item.add_argument("--test-end", default="2023-12-31")
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    result = run(args)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
