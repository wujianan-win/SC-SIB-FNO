"""Merge per-variant mechanism evaluation JSON files.

The original line-A evaluation file contains the four baseline variants.  An
improved variant is evaluated in its own run (possibly under a different
output root) and can be appended to the original file here.  This keeps the
per-batch records aligned so time-block bootstrap and summary analysis can
treat the old and new variants as one experiment set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_alignment(base: dict, added: dict, path: Path) -> None:
    for key in (
        "seed",
        "validation_start",
        "validation_end",
        "samples",
        "batches",
        "last_target_time",
    ):
        if key in base and key in added and base[key] != added[key]:
            raise ValueError(
                f"{path.name}: mismatch for {key}: {base[key]!r} != {added[key]!r}"
            )
    base_targets = base.get("per_batch", {}).get("targets")
    added_targets = added.get("per_batch", {}).get("targets")
    if base_targets is not None and added_targets is not None:
        if base_targets != added_targets:
            raise ValueError(f"{path.name}: per-batch targets do not match")
    if base_targets is not None and added_targets is None:
        raise ValueError(f"{path.name}: missing per-batch targets")
    if added_targets is not None:
        for variant, records in added.get("per_batch", {}).get(
            "variants", {}
        ).items():
            for mode, values in records.items():
                expected = len(base_targets)
                # Non-stochastic variants have no hard-sampling records; the
                # evaluator stores those as empty lists.
                valid_lengths = {expected} if mode == "expected" else {0, expected}
                if len(values) not in valid_lengths:
                    raise ValueError(
                        f"{path.name}: {variant}.{mode} has {len(values)} "
                        f"records, expected {expected}"
                    )


def merge(
    base_path: Path,
    added_paths: Sequence[Path],
    output: Path,
    overwrite: bool = False,
) -> dict:
    base = _load(base_path)
    merged = json.loads(json.dumps(base))
    for path in added_paths:
        added = _load(path)
        _check_alignment(base, added, path)
        overlap = sorted(
            set(merged["variants"]).intersection(added["variants"])
        )
        if overlap and not overwrite:
            raise ValueError(
                f"{path.name}: variants already present: {overlap}"
            )
        merged["variants"].update(added["variants"])
        merged.setdefault("per_batch", {})
        merged["per_batch"].setdefault("targets", added["per_batch"]["targets"])
        merged["per_batch"].setdefault("variants", {})
        merged["per_batch"]["variants"].update(
            added["per_batch"]["variants"]
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "variants": list(merged["variants"]),
                "batches": merged["batches"],
            },
            indent=2,
        )
    )
    return merged


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(description=__doc__)
    item.add_argument("--base", required=True, type=Path)
    item.add_argument("--add", required=True, nargs="+", type=Path)
    item.add_argument("--output", required=True, type=Path)
    item.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite variants that already exist in the base file.",
    )
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    merge(args.base, args.add, args.output, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
