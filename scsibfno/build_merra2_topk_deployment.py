"""Build deterministic top-k deployment checkpoints from a learned-prior run.

A hard top-k gate has no gradient with respect to its gate logits.  Training a
``deterministic_topk`` variant from scratch therefore leaves its context prior
untrained.  The corrected main method trains the context prior with the
stochastic gate and then switches to deterministic top-k inference.  The same
inference-mode conversion is also used for soft-expected deterministic
controls.  This script performs only that conversion: it copies the learned
weights and changes the variant label stored in the checkpoint config.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Sequence

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(
        description="Convert trained static-prior checkpoints to deterministic top-k deployment."
    )
    item.add_argument("--output-root", required=True)
    item.add_argument("--source-variant", default="scsib_std_static_prior")
    item.add_argument("--target-variant", default="scsib_std_static_prior_topk")
    item.add_argument("--seeds", type=int, nargs="+", required=True)
    item.add_argument("--overwrite", action="store_true")
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    # Import after parsing so --help remains lightweight.
    from train_merra2_mechanism import output_name

    root = Path(args.output_root).resolve()
    for seed in args.seeds:
        source = root / output_name(args.source_variant, seed)
        target = root / output_name(args.target_variant, seed)
        source_checkpoint = source / "latest.pt"
        if not source_checkpoint.exists():
            raise FileNotFoundError(source_checkpoint)
        target_checkpoint = target / "latest.pt"
        if target_checkpoint.exists() and not args.overwrite:
            raise FileExistsError(
                f"{target_checkpoint} already exists; pass --overwrite to replace it"
            )
        checkpoint = torch.load(
            source_checkpoint, map_location="cpu", weights_only=False
        )
        config = dict(checkpoint["config"])
        source_variant = config["variant"]
        if source_variant == "soft_expected_static_prior":
            deployment_mode = "deterministic_topk_from_soft_expected_trained_prior"
        elif source_variant == "scsib_std_static_prior":
            deployment_mode = "deterministic_topk_from_stochastic_trained_prior"
        else:
            deployment_mode = f"deterministic_topk_from_{source_variant}"
        config["variant"] = args.target_variant
        target.mkdir(parents=True, exist_ok=True)
        deployed = {
            "config": config,
            "model": checkpoint["model"],
            "history": checkpoint.get("history", []),
            "deployment": {
                "mode": deployment_mode,
                "source_checkpoint": str(source_checkpoint),
                "source_sha256": sha256(source_checkpoint),
                "source_variant": source_variant,
                "target_variant": args.target_variant,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        }
        torch.save(deployed, target_checkpoint)
        (target / "deployment_provenance.json").write_text(
            json.dumps(deployed["deployment"], indent=2), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "seed": seed,
                    "source": str(source_checkpoint),
                    "target": str(target_checkpoint),
                    "mode": deployed["deployment"]["mode"],
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
