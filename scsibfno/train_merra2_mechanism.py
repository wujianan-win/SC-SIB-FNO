"""Train SC-SIB mechanism ablations from one shared MERRA-2 stream.

Line-A experiment for the thesis: compare the stochastic, context-conditioned
spectral gate with matched deterministic / all-gate / no-context-prior
variants under the *same* backbone, data, optimisation budget and seeds.

Every variant owns its model, optimizer, loss, RNG trajectory and checkpoint.
Only the authenticated NASA input stream is shared.  Validation here uses the
expected posterior gate, which is the same protocol as the original SC-SIB
accuracy experiment; a separate evaluator is used for hard-sampled gates and
calibration.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .merra2_stream import MERRA2OnDemand, default_compact_cache_root
from .attention_unet import AttentionUNet
from .train_merra2_scsib import (
    SCSIBFNO,
    StandardFNO,
    TrainConfig,
    batches,
    latitude_weighted_dust_mse,
    save_checkpoint,
    seed_everything,
    spectral_amplitude_loss,
    tensor_batch,
)
from .train_merra2_v11_multimix import (
    atomic_json_save,
    evaluation_metrics,
    new_evaluation_state,
    save_group_checkpoint,
    update_evaluation_state,
)


# The exact same backbone is used in all four runs.  The flags mirror the
# variant mapping in ``train_merra2_scsib.run`` so these runs are directly
# comparable with the original single-model V1 scripts.
VARIANT_SPECS: dict[str, dict[str, object]] = {
    "scsib": {
        "use_context_prior": True,
        "gate_mode": "stochastic",
        "use_context_in_lift": True,
    },
    "scsib_no_context_prior": {
        "use_context_prior": False,
        "gate_mode": "stochastic",
        "use_context_in_lift": True,
    },
    "deterministic_topk": {
        "use_context_prior": True,
        "gate_mode": "deterministic_topk",
        "use_context_in_lift": True,
    },
    "fno": {
        "use_context_prior": False,
        "gate_mode": "all",
        "use_context_in_lift": False,
    },
    # Independent canonical FNO baseline.  It gets the same coordinates,
    # context lift inputs and residual forecast output as the SC-SIB family,
    # but no gating, context prior, spectral-energy update or local mixer.
    "fno_standard": {
        "architecture": "standard_fno",
        "use_context_prior": False,
        "gate_mode": "all",
        "use_context_in_lift": True,
        "use_residual": True,
    },
    # Line-A follow-up: standardize the context-prior logits per sample,
    # matching the normalized score scale of the original synthetic SC-SIB
    # implementation.  This prevents the learned gate temperature from being
    # silently redefined by unbounded prior-logit growth.
    "scsib_std": {
        "use_context_prior": True,
        "gate_mode": "stochastic",
        "use_context_in_lift": True,
        "standardize_gate_logits": True,
    },
    # Matched causal ablations under the same standardized gate logits.
    "deterministic_topk_std": {
        "use_context_prior": True,
        "gate_mode": "deterministic_topk",
        "use_context_in_lift": True,
        "standardize_gate_logits": True,
    },
    "scsib_std_no_context_prior": {
        "use_context_prior": False,
        "gate_mode": "stochastic",
        "use_context_in_lift": True,
        "standardize_gate_logits": True,
    },
    "scsib_std_static_prior": {
        "use_context_prior": True,
        "gate_mode": "stochastic",
        "use_context_in_lift": True,
        "standardize_gate_logits": True,
        "use_energy_update": False,
    },
    # Complete the context-prior x stochasticity factorial in the no-energy
    # branch selected for the paper's method.
    "scsib_std_no_context_prior_static_prior": {
        "use_context_prior": False,
        "gate_mode": "stochastic",
        "use_context_in_lift": True,
        "standardize_gate_logits": True,
        "use_energy_update": False,
    },
    "deterministic_topk_static_prior": {
        "use_context_prior": True,
        "gate_mode": "deterministic_topk",
        "use_context_in_lift": True,
        "standardize_gate_logits": True,
        "use_energy_update": False,
    },
    "deterministic_topk_no_context_prior_static_prior": {
        "use_context_prior": False,
        "gate_mode": "deterministic_topk",
        "use_context_in_lift": True,
        "standardize_gate_logits": True,
        "use_energy_update": False,
    },
    # Deployment-only corrected main method: reuse the learned prior from the
    # stochastically trained static-prior checkpoint and switch to deterministic
    # top-k inference.  The prior is not trainable through a hard top-k gate;
    # this variant is therefore built from an already trained stochastic gate
    # model rather than trained from scratch.
    "scsib_std_static_prior_topk": {
        "use_context_prior": True,
        "gate_mode": "deterministic_topk",
        "use_context_in_lift": True,
        "standardize_gate_logits": True,
        "use_energy_update": False,
        "deployment_only": True,
    },
    # Fair deterministic-training control.  Forward masks are hard top-k, but
    # gradients for the gate logits use the soft posterior through a
    # straight-through estimator, so the context prior is trainable.
    "deterministic_topk_ste_static_prior": {
        "use_context_prior": True,
        "gate_mode": "deterministic_topk_ste",
        "use_context_in_lift": True,
        "standardize_gate_logits": True,
        "use_energy_update": False,
    },
    # Second deterministic-training control: a mean-field/soft expected gate.
    # The context prior, context lift, standardization and inference budget are
    # matched to the stochastic A1 branch; only training-time gate use differs.
    "soft_expected_static_prior": {
        "use_context_prior": True,
        "gate_mode": "soft_expected",
        "use_context_in_lift": True,
        "standardize_gate_logits": True,
        "use_energy_update": False,
    },
    # Deterministic top-k deployment of the soft-expected-trained model, for
    # comparison with the final A1 top-k deployment under the same inference.
    "soft_expected_static_prior_topk": {
        "use_context_prior": True,
        "gate_mode": "deterministic_topk",
        "use_context_in_lift": True,
        "standardize_gate_logits": True,
        "use_energy_update": False,
        "deployment_only": True,
    },
    # Modern attention baseline: a convolutional U-Net encoder/decoder with
    # bottleneck self-attention.  It uses the same input/context lift and
    # residual head as FNO/SC-SIB, the same data and step budget, but no
    # spectral gating, context prior, or spectral-energy path.
    "attention_unet": {
        "architecture": "attention_unet",
        "use_context_prior": False,
        "gate_mode": "all",
        "use_context_in_lift": True,
        "use_residual": True,
    },
}

# Keep the original line-A parser defaults stable; improved variants must be
# requested explicitly so old output roots and resumes are not changed.
BASELINE_VARIANTS: tuple[str, ...] = (
    "scsib",
    "scsib_no_context_prior",
    "deterministic_topk",
    "fno",
)


def output_name(variant: str, seed: int) -> str:
    return f"mechanism_{variant}_seed_{seed}_2017_2022"


def model_for(config: TrainConfig, device: torch.device) -> torch.nn.Module:
    spec = VARIANT_SPECS[config.variant]
    if spec.get("architecture") == "standard_fno":
        return StandardFNO(
            width=config.width,
            depth=config.depth,
            modes_y=config.modes_y,
            modes_x=config.modes_x,
            use_context_in_lift=bool(spec["use_context_in_lift"]),
            use_residual=bool(spec.get("use_residual", True)),
        ).to(device)
    if spec.get("architecture") == "attention_unet":
        return AttentionUNet(
            width=config.width,
            depth=min(int(config.depth), 4),
            use_context_in_lift=bool(spec["use_context_in_lift"]),
            use_residual=bool(spec.get("use_residual", True)),
            dropout=float(config.dropout),
        ).to(device)
    return SCSIBFNO(
        width=config.width,
        depth=config.depth,
        modes_y=config.modes_y,
        modes_x=config.modes_x,
        context_rank=config.context_rank,
        budget_ratio=config.budget_ratio,
        temperature=config.temperature,
        use_context_prior=bool(spec["use_context_prior"]),
        gate_mode=str(spec["gate_mode"]),
        use_context_in_lift=bool(spec["use_context_in_lift"]),
        dropout=config.dropout,
        standardize_gate_logits=bool(
            spec.get("standardize_gate_logits", False)
        ),
        use_energy_update=bool(spec.get("use_energy_update", True)),
    ).to(device)


def build_config(args: argparse.Namespace, variant: str, output: Path) -> TrainConfig:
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
        objective="v1",
        dust_weight=2.0,
        dust_mix=0.20,
        seed=args.seed,
        variant=variant,
        width=args.width,
        depth=args.depth,
        modes_y=args.modes_y,
        modes_x=args.modes_x,
        context_rank=args.context_rank,
        budget_ratio=args.budget_ratio,
        temperature=args.temperature,
        dropout=args.dropout,
        max_train_steps=args.max_train_steps,
        max_eval_steps=args.max_eval_steps,
        checkpoint_every_steps=args.checkpoint_every_steps,
        resume=args.resume,
        skip_test=True,
        standardize_gate_logits=bool(
            VARIANT_SPECS[variant].get("standardize_gate_logits", False)
        ),
        use_energy_update=bool(
            VARIANT_SPECS[variant].get("use_energy_update", True)
        ),
    )


def run(args: argparse.Namespace) -> dict:
    output_root = Path(args.output_root).resolve()
    group_dir = (
        Path(args.group_dir).resolve()
        if args.group_dir
        else output_root / f"mechanism_shared_seed_{args.seed}"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    group_dir.mkdir(parents=True, exist_ok=True)

    variants = tuple(dict.fromkeys(args.variants))
    unknown = sorted(set(variants).difference(VARIANT_SPECS))
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")
    if not variants:
        raise ValueError("at least one variant is required")

    outputs = {
        variant: output_root / output_name(variant, args.seed)
        for variant in variants
    }
    for output in outputs.values():
        output.mkdir(parents=True, exist_ok=True)
    if all((output / "validation_summary.json").exists() for output in outputs.values()):
        return {
            "status": "already_complete",
            "outputs": [str(path) for path in outputs.values()],
        }

    use_compact_cache = not bool(getattr(args, "no_compact_cache", False))
    offline_cache = bool(getattr(args, "offline_cache", False))
    if offline_cache and not use_compact_cache:
        raise ValueError("--offline-cache requires the compact cache")
    if use_compact_cache:
        cache_root = (
            Path(args.compact_cache_root).expanduser().resolve()
            if getattr(args, "compact_cache_root", None)
            else default_compact_cache_root(output_root)
        )
    else:
        cache_root = group_dir / "no_raw_data_cache"
    provider = MERRA2OnDemand(cache_root)
    print(
        json.dumps(
            {
                "phase": "data_cache",
                "compact_daily_cache": use_compact_cache,
                "cache_root": str(cache_root),
            }
        ),
        flush=True,
    )
    if not offline_cache:
        if os.environ.get("EARTHDATA_TOKEN") or (
            os.environ.get("EARTHDATA_USERNAME")
            and os.environ.get("EARTHDATA_PASSWORD")
        ):
            login_strategy = "environment"
        else:
            login_strategy = "netrc"
        provider.authenticate(strategy=login_strategy)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(
            json.dumps(
                {
                    "phase": "device",
                    "device": torch.cuda.get_device_name(0),
                    "vram_gb": round(
                        torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
                    ),
                }
            ),
            flush=True,
        )

    configs = {
        variant: build_config(args, variant, outputs[variant])
        for variant in variants
    }
    seed_everything(args.seed)
    all_standard = all(
        str(VARIANT_SPECS[variant].get("architecture", "scsib"))
        == "standard_fno"
        for variant in variants
    )
    template_architecture = "standard_fno" if all_standard else "scsib"
    template_config = copy.deepcopy(configs[next(iter(configs))])
    template_config.variant = "fno_standard" if all_standard else "scsib"
    template = model_for(template_config, device)
    template_state = copy.deepcopy(template.state_dict())
    independent_cpu_rng_state = torch.get_rng_state().clone()
    independent_cuda_rng_states = (
        [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else []
    )
    del template

    runs: dict[str, dict] = {}
    for variant, config in configs.items():
        model = model_for(config, device)
        if variant == "fno":
            # The no-context lift has no context slots.  Keep the common
            # x/coordinate initial weights from the full template so the
            # comparison is not confounded by a fresh random initialisation.
            state_without_lift = {
                name: value
                for name, value in template_state.items()
                if not name.startswith("lift.")
            }
            missing, unexpected = model.load_state_dict(
                state_without_lift, strict=False
            )
            if set(missing) != {"lift.weight", "lift.bias"} or unexpected:
                raise RuntimeError(
                    f"unexpected template load result: missing={missing}, "
                    f"unexpected={unexpected}"
                )
            with torch.no_grad():
                model.lift.weight.data[:, :54].copy_(
                    template_state["lift.weight"][:, :54]
                )
                model.lift.weight.data[:, 54:56].copy_(
                    template_state["lift.weight"][:, 62:64]
                )
                model.lift.bias.data.copy_(template_state["lift.bias"])
        else:
            variant_architecture = str(
                VARIANT_SPECS[variant].get("architecture", "scsib")
            )
            if variant_architecture == template_architecture:
                model.load_state_dict(template_state)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        runs[variant] = {
            "model": model,
            "optimizer": optimizer,
            "config": config,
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
        "entropy",
    )
    train_totals = {
        variant: {metric: 0.0 for metric in total_keys} for variant in variants
    }
    step = 0
    resumed_from_step = 0
    last_target_time = ""
    phase = "train"
    checkpoint_path = group_dir / "group_progress.pt"
    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if set(checkpoint["models"]) != set(runs):
            raise RuntimeError("group checkpoint variant set does not match")
        phase = str(checkpoint["phase"])
        step = int(checkpoint["step"])
        resumed_from_step = step
        last_target_time = str(checkpoint["last_target_time"])
        train_totals = checkpoint["train_totals"]
        for variant in variants:
            for metric in total_keys:
                train_totals[variant].setdefault(metric, 0.0)
        for variant, item in runs.items():
            item["model"].load_state_dict(checkpoint["models"][variant])
            item["optimizer"].load_state_dict(checkpoint["optimizers"][variant])
            item["cpu_rng_state"] = checkpoint["cpu_rng_states"][variant].cpu()
            item["cuda_rng_states"] = [
                state.cpu() for state in checkpoint["cuda_rng_states"][variant]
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
        for x_np, y_np, times in batches(
            provider,
            resume_start,
            args.train_end,
            args.batch_size,
            start_after_time=start_after_time,
            memory_only=not use_compact_cache,
        ):
            x, y, context = tensor_batch(x_np, y_np, times, device)
            next_step = step + 1
            for variant, item in runs.items():
                torch.set_rng_state(item["cpu_rng_state"])
                if torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(item["cuda_rng_states"])
                optimizer = item["optimizer"]
                model = item["model"]
                config = item["config"]
                optimizer.zero_grad(set_to_none=True)
                prediction, stats = model(x, context)
                mse = F.mse_loss(prediction, y)
                global_mse = mse
                dust_mse = latitude_weighted_dust_mse(prediction, y)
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
                    "entropy": stats["entropy"],
                }
                for metric, value in values.items():
                    train_totals[variant][metric] += float(value.detach())
            step = next_step
            last_target_time = str(times[-1])
            if step % 10 == 0:
                for variant, item in runs.items():
                    event = {
                        "phase": "train",
                        "variant": variant,
                        "epoch": 1,
                        "step": step,
                        "resumed_from_step": resumed_from_step,
                        "shared_data_stream": True,
                        "mean_loss": train_totals[variant]["loss"] / step,
                        "mean_global_mse": train_totals[variant]["global_mse"] / step,
                        "mean_dust_mse": train_totals[variant]["dust_mse"] / step,
                        "mean_retention": train_totals[variant]["retention"] / step,
                        "mean_kl": train_totals[variant]["kl"] / step,
                        "mean_entropy": train_totals[variant]["entropy"] / step,
                        "elapsed_s": round(time.perf_counter() - started, 1),
                        "last_target_time": last_target_time,
                    }
                    print(json.dumps(event), flush=True)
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
        variant: {
            metric: value / max(step, 1)
            for metric, value in train_totals[variant].items()
        }
        | {
            "steps": step,
            "steps_this_run": step - resumed_from_step,
            "resumed_from_step": resumed_from_step,
            "shared_data_stream": True,
        }
        for variant in variants
    }

    validation_progress = group_dir / "validation_progress.json"
    validation_states = {variant: new_evaluation_state() for variant in variants}
    validation_steps = 0
    validation_resumed_from = 0
    validation_last_time = ""
    if args.resume and validation_progress.exists():
        progress = json.loads(validation_progress.read_text(encoding="utf-8"))
        validation_states = progress["states"]
        validation_steps = int(progress["steps"])
        validation_resumed_from = validation_steps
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
            memory_only=not use_compact_cache,
        ):
            x, y, context = tensor_batch(x_np, y_np, times, device)
            for variant, item in runs.items():
                prediction, stats = item["model"](x, context)
                update_evaluation_state(
                    validation_states[variant], prediction, y, x, stats
                )
            validation_steps += 1
            validation_last_time = str(times[-1])
            if validation_steps % 10 == 0:
                for variant, item in runs.items():
                    metrics = evaluation_metrics(
                        validation_states[variant], validation_steps
                    )
                    event = {
                        "phase": "validation",
                        "variant": variant,
                        "step": validation_steps,
                        "nrmse_so_far": metrics["nrmse"],
                        "retention_so_far": metrics["retention"],
                        "gate_evaluation": "expected",
                        "shared_data_stream": True,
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
    for variant, item in runs.items():
        validation = evaluation_metrics(
            validation_states[variant], validation_steps
        )
        validation["steps_this_run"] = validation_steps - validation_resumed_from
        validation["resumed_from_step"] = validation_resumed_from
        history = [
            {
                "epoch": 1,
                "train": train_metrics[variant],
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
            "compact_daily_cache": use_compact_cache,
            "compact_daily_cache_root": str(cache_root) if use_compact_cache else None,
            "shared_data_stream": True,
            "gate_evaluation": "expected",
            "config": asdict(item["config"]),
            "history": history,
            "test": None,
            "status": "validation_complete_test_not_run",
        }
        atomic_json_save(summary, output / "validation_summary.json")
        summaries[variant] = summary
    validation_progress.unlink(missing_ok=True)
    atomic_json_save(
        {
            "status": "complete",
            "seed": args.seed,
            "variants": list(variants),
            "outputs": [str(path) for path in outputs.values()],
        },
        group_dir / "group_complete.json",
    )
    return summaries


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(description=__doc__)
    item.add_argument("--output-root", required=True)
    item.add_argument("--group-dir")
    item.add_argument("--compact-cache-root")
    item.add_argument("--no-compact-cache", action="store_true")
    item.add_argument(
        "--offline-cache",
        action="store_true",
        help="Use an already complete compact cache and skip Earthdata login.",
    )
    item.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(VARIANT_SPECS),
        default=list(BASELINE_VARIANTS),
    )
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
