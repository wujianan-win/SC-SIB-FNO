"""Diagnose posterior-vs-prior gate behavior in the mechanism variants.

This is a mechanism diagnostic, not a new metric for selecting models.  For the
stochastic variants it captures the input and context entering every spectral
block, recomputes the budget-constrained Bernoulli posterior and prior at the
model's temperature, and records:

* KL(posterior || prior) and mean absolute probability difference;
* whether the posterior and prior prefer the same hard gate mask;
* how concentrated (near-binary) the gate probabilities are;
* how often an actual hard gate sample agrees with the thresholded posterior
  and prior masks;
* how much the thresholded masks and gate probabilities change between
  selected validation batches, which tests whether the prior is
  context-sensitive.

The recomputed mean KL is compared with the KL reported by the model's own
forward pass as a consistency check.  The diagnostic uses the 2022 validation
stream only and does not modify checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Sequence

import torch

from .evaluate_merra2_mechanism import STOCHASTIC_VARIANTS, load_model
from .merra2_stream import MERRA2OnDemand, default_compact_cache_root
from .train_merra2_mechanism import output_name
from .train_merra2_scsib import (
    batches,
    bernoulli_kl,
    exact_budget_probabilities,
    tensor_batch,
)
from .train_merra2_v11_multimix import atomic_json_save


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def gate_probability_statistics(
    module: torch.nn.Module,
    hidden: torch.Tensor,
    context: torch.Tensor,
    hard_samples: int,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    """Recompute the module's posterior and prior gates for captured inputs."""
    _, _, height, width = hidden.shape
    spectrum = torch.fft.rfft2(hidden, norm="ortho")
    max_y = min(int(module.modes_y), height // 2)
    max_x = min(int(module.modes_x), spectrum.shape[-1])
    positive = spectrum[:, :, :max_y, :max_x]
    negative = spectrum[:, :, -max_y:, :max_x]
    selected = torch.cat([positive, negative], dim=2)

    prior_logits = module.base_prior[None, :, : 2 * max_y, :max_x]
    if module.use_context_prior:
        coefficients = module.context_encoder(context)
        basis = module.context_basis[:, :, : 2 * max_y, :max_x]
        prior_logits = prior_logits + torch.einsum(
            "br,rcyx->bcyx", coefficients, basis
        )
    if getattr(module, "standardize_gate_logits", False):
        prior_logits = (
            prior_logits
            - prior_logits.mean(dim=(-3, -2, -1), keepdim=True)
        ) / (
            prior_logits.std(dim=(-3, -2, -1), keepdim=True, correction=0)
            + 1.0e-6
        )
    if getattr(module, "use_energy_update", True):
        energy = torch.log1p(selected.abs().square())
        centered = (
            energy - energy.mean(dim=(-3, -2, -1), keepdim=True)
        ) / (energy.std(dim=(-3, -2, -1), keepdim=True) + 1.0e-6)
        posterior_logits = (
            prior_logits + module.energy_scale.sigmoid() * centered
        )
    else:
        posterior_logits = prior_logits
    posterior = exact_budget_probabilities(
        posterior_logits, module.budget_ratio, module.temperature
    )
    prior = exact_budget_probabilities(
        prior_logits, module.budget_ratio, module.temperature
    )

    threshold_mask = (posterior >= 0.5).to(posterior.dtype)
    prior_mask = (prior >= 0.5).to(prior.dtype)
    q_clamped = posterior.clamp(1.0e-6, 1.0 - 1.0e-6)
    entropy = -(
        q_clamped * q_clamped.log()
        + (1.0 - q_clamped) * (1.0 - q_clamped).log()
    ).mean()

    hard_agreement = []
    hard_prior_agreement = []
    hard_retention = []
    for _ in range(max(int(hard_samples), 1)):
        sampled = (torch.rand_like(posterior) < posterior).to(posterior.dtype)
        hard_agreement.append(
            float((sampled == threshold_mask).float().mean().item())
        )
        hard_prior_agreement.append(
            float((sampled == prior_mask).float().mean().item())
        )
        hard_retention.append(float(sampled.mean().item()))

    stats = {
        "kl_posterior_prior": float(bernoulli_kl(posterior, prior).item()),
        "mean_abs_probability_difference": float(
            (posterior - prior).abs().mean().item()
        ),
        "mask_agreement": float(
            (threshold_mask == prior_mask).float().mean().item()
        ),
        "mask_change_fraction": float(
            (threshold_mask != prior_mask).float().mean().item()
        ),
        "posterior_uncertain_fraction": float(
            ((posterior > 0.05) & (posterior < 0.95)).float().mean().item()
        ),
        "prior_uncertain_fraction": float(
            ((prior > 0.05) & (prior < 0.95)).float().mean().item()
        ),
        "posterior_expected_retention": float(posterior.mean().item()),
        "prior_expected_retention": float(prior.mean().item()),
        "posterior_threshold_retention": float(threshold_mask.mean().item()),
        "prior_threshold_retention": float(prior_mask.mean().item()),
        "posterior_entropy_nats": float(entropy.item()),
        "energy_scale": float(module.energy_scale.sigmoid().item()),
        "hard_sample_threshold_agreement": _mean(hard_agreement),
        "hard_sample_prior_agreement": _mean(hard_prior_agreement),
        "hard_sample_retention": _mean(hard_retention),
    }
    state = {
        "posterior": threshold_mask,
        "prior": prior_mask,
        "posterior_probability": posterior,
        "prior_probability": prior,
    }
    return stats, state


def diagnose(args: argparse.Namespace) -> dict:
    output_root = Path(args.output_root).resolve()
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
        cache_root = (
            Path(args.cache_root).resolve()
            if args.cache_root
            else output_root / "mechanism_gate_diagnostics_no_raw_cache"
        )
    provider = MERRA2OnDemand(cache_root)
    if not offline_cache:
        if os.environ.get("EARTHDATA_TOKEN") or (
            os.environ.get("EARTHDATA_USERNAME")
            and os.environ.get("EARTHDATA_PASSWORD")
        ):
            strategy = "environment"
        else:
            strategy = "netrc"
        provider.authenticate(strategy=strategy)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variants = tuple(args.variants)
    if not variants or any(v not in STOCHASTIC_VARIANTS for v in variants):
        raise ValueError(
            "gate diagnostics are only defined for stochastic variants: "
            f"{sorted(STOCHASTIC_VARIANTS)}"
        )
    runs = {}
    for variant in variants:
        output = output_root / output_name(variant, args.seed)
        if not (output / "latest.pt").exists():
            raise FileNotFoundError(f"missing {output / 'latest.pt'}")
        model, checkpoint = load_model(output, device)
        runs[variant] = {
            "model": model,
            "config": checkpoint["config"],
            "output": output,
        }

    batch_stride = max(int(args.batch_stride), 1)
    hard_samples = max(int(args.hard_samples), 1)
    selected = 0
    iterated = 0
    last_target_time = ""
    per_variant: dict[str, list[dict]] = {variant: [] for variant in variants}
    reported: dict[str, list[dict[str, float]]] = {
        variant: [] for variant in variants
    }
    previous_masks: dict[str, list[dict[str, torch.Tensor]] | None] = {
        variant: None for variant in variants
    }
    cross_batch_prior: dict[str, list[float]] = {
        variant: [] for variant in variants
    }
    cross_batch_posterior: dict[str, list[float]] = {
        variant: [] for variant in variants
    }
    cross_batch_prior_probability: dict[str, list[float]] = {
        variant: [] for variant in variants
    }
    cross_batch_posterior_probability: dict[str, list[float]] = {
        variant: [] for variant in variants
    }
    torch.manual_seed(int(args.random_seed))

    captures: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def install_hooks(model: torch.nn.Module) -> list[object]:
        def make_hook(index: int):
            def hook(module, hook_args, hook_kwargs):
                hidden = hook_args[0]
                context = (
                    hook_args[1]
                    if len(hook_args) > 1
                    else hook_kwargs["context"]
                )
                captures[index] = (hidden.detach(), context.detach())

            return hook

        return [
            block.spectral.register_forward_pre_hook(
                make_hook(index), with_kwargs=True
            )
            for index, block in enumerate(model.blocks)
        ]

    handles = {
        variant: install_hooks(item["model"])
        for variant, item in runs.items()
    }
    try:
        with torch.no_grad():
            for x_np, y_np, times in batches(
                provider,
                args.validation_start,
                args.validation_end,
                args.batch_size,
                memory_only=not use_compact_cache,
            ):
                iterated += 1
                if (iterated - 1) % batch_stride != 0:
                    continue
                selected += 1
                last_target_time = str(times[-1])
                x, _, context = tensor_batch(x_np, y_np, times, device)
                for variant, item in runs.items():
                    captures.clear()
                    _, stats = item["model"](x, context, sample_gates=False)
                    reported[variant].append(
                        {
                            "kl": float(stats["kl"].item()),
                            "retention": float(stats["retention"].item()),
                            "entropy": float(stats["entropy"].item()),
                        }
                    )
                    block_records = []
                    current_masks = []
                    previous = previous_masks[variant]
                    for index, block in enumerate(item["model"].blocks):
                        hidden, block_context = captures[index]
                        stats, masks = gate_probability_statistics(
                            block.spectral,
                            hidden,
                            block_context,
                            hard_samples,
                        )
                        record = {
                            "block": index,
                            **stats,
                        }
                        if previous is not None:
                            previous_prior = previous[index]["prior"]
                            previous_posterior = previous[index]["posterior"]
                            if (
                                previous_prior.shape == masks["prior"].shape
                                and previous_posterior.shape
                                == masks["posterior"].shape
                            ):
                                prior_change = float(
                                    (
                                        masks["prior"] != previous_prior
                                    ).float().mean().item()
                                )
                                posterior_change = float(
                                    (
                                        masks["posterior"]
                                        != previous_posterior
                                    ).float().mean().item()
                                )
                                prior_probability_change = float(
                                    (
                                        masks["prior_probability"]
                                        - previous[index][
                                            "prior_probability"
                                        ]
                                    )
                                    .abs()
                                    .mean()
                                    .item()
                                )
                                posterior_probability_change = float(
                                    (
                                        masks["posterior_probability"]
                                        - previous[index][
                                            "posterior_probability"
                                        ]
                                    )
                                    .abs()
                                    .mean()
                                    .item()
                                )
                                record[
                                    "cross_batch_prior_mask_change"
                                ] = prior_change
                                record[
                                    "cross_batch_posterior_mask_change"
                                ] = posterior_change
                                record[
                                    "cross_batch_prior_probability_difference"
                                ] = prior_probability_change
                                record[
                                    "cross_batch_posterior_probability_difference"
                                ] = posterior_probability_change
                                cross_batch_prior[variant].append(prior_change)
                                cross_batch_posterior[variant].append(
                                    posterior_change
                                )
                                cross_batch_prior_probability[variant].append(
                                    prior_probability_change
                                )
                                cross_batch_posterior_probability[
                                    variant
                                ].append(posterior_probability_change)
                        current_masks.append(masks)
                        block_records.append(record)
                    previous_masks[variant] = current_masks
                    per_variant[variant].append(
                        {
                            "batch": selected,
                            "last_target_time": last_target_time,
                            "blocks": block_records,
                        }
                    )
                if args.max_batches and selected >= args.max_batches:
                    break
    finally:
        for item_handles in handles.values():
            for handle in item_handles:
                handle.remove()

    result: dict[str, object] = {
        "seed": args.seed,
        "validation_start": args.validation_start,
        "validation_end": args.validation_end,
        "batches": selected,
        "batches_iterated": iterated,
        "batch_stride": batch_stride,
        "batch_size": args.batch_size,
        "samples": selected * args.batch_size,
        "hard_samples": hard_samples,
        "random_seed": args.random_seed,
        "last_target_time": last_target_time,
        "variants": {},
    }
    metric_keys = [
        "kl_posterior_prior",
        "mean_abs_probability_difference",
        "mask_agreement",
        "mask_change_fraction",
        "posterior_uncertain_fraction",
        "prior_uncertain_fraction",
        "posterior_expected_retention",
        "prior_expected_retention",
        "posterior_threshold_retention",
        "prior_threshold_retention",
        "posterior_entropy_nats",
        "energy_scale",
        "hard_sample_threshold_agreement",
        "hard_sample_prior_agreement",
        "hard_sample_retention",
    ]
    for variant, item in runs.items():
        block_records = [
            record
            for batch_record in per_variant[variant]
            for record in batch_record["blocks"]
        ]
        aggregate = {
            key: _mean([record[key] for record in block_records])
            for key in metric_keys
        }
        reported_aggregate = {
            key: _mean(
                [record[key] for record in reported[variant]]
            )
            for key in ("kl", "retention", "entropy")
        }
        result["variants"][variant] = {
            "output": str(item["output"]),
            "config": item["config"],
            "batches": len(per_variant[variant]),
            "blocks_per_batch": len(item["model"].blocks),
            "aggregate": aggregate,
            "reported_forward_average": reported_aggregate,
            "cross_batch_gate_change": {
                "prior_mask_change": _mean(cross_batch_prior[variant]),
                "posterior_mask_change": _mean(
                    cross_batch_posterior[variant]
                ),
                "prior_probability_abs_difference": _mean(
                    cross_batch_prior_probability[variant]
                ),
                "posterior_probability_abs_difference": _mean(
                    cross_batch_posterior_probability[variant]
                ),
                "transitions": len(cross_batch_prior[variant]),
            },
            "per_batch": per_variant[variant],
        }
    return result


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(description=__doc__)
    item.add_argument("--output-root", required=True)
    item.add_argument("--cache-root")
    item.add_argument("--compact-cache-root")
    item.add_argument("--no-compact-cache", action="store_true")
    item.add_argument(
        "--offline-cache",
        action="store_true",
        help="read only from a complete compact daily cache; skip Earthdata authentication",
    )
    item.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(sorted(STOCHASTIC_VARIANTS)),
        default=["scsib", "scsib_no_context_prior"],
    )
    item.add_argument("--seed", type=int, default=20261123)
    item.add_argument("--batch-size", type=int, default=2)
    item.add_argument("--max-batches", type=int, default=32)
    item.add_argument("--batch-stride", type=int, default=1)
    item.add_argument("--hard-samples", type=int, default=8)
    item.add_argument("--random-seed", type=int, default=20261224)
    item.add_argument("--validation-start", default="2022-01-01")
    item.add_argument("--validation-end", default="2022-12-31")
    item.add_argument("--output")
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    result = diagnose(args)
    output = (
        Path(args.output)
        if args.output
        else Path(args.output_root).resolve()
        / f"mechanism_gate_diagnostics_seed_{args.seed}.json"
    )
    atomic_json_save(result, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "batches": result["batches"],
                "samples": result["samples"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
