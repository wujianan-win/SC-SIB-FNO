"""Detached supervisor for the remaining single-variant 10-seed causal runs.

Training jobs are restarted with ``--resume`` whenever a run dies before its
validation summary is written.  The supervisor itself is intentionally small
and does not use the GPU.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-training" / "Scripts" / "python.exe"
TRAINER = ROOT / "code" / "train_merra2_mechanism.py"
SCREEN = ROOT / "outputs" / "improved_v2_screen"
ANA = ROOT / "outputs" / "improved_v2_analysis"
STATUS = ANA / "causal10_supervisor_status.txt"


def log(message: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def summary_path(variant: str, seed: int) -> Path:
    return SCREEN / f"mechanism_{variant}_seed_{seed}_2017_2022" / "validation_summary.json"


def group_dir(variant: str, seed: int, new_seed: bool) -> Path:
    if new_seed and seed == 20261129 and variant == "scsib_std_static_prior":
        # Preserve the already-advanced A1 seed7 run.
        return SCREEN / "causal10_a1_seed_20261129"
    return SCREEN / f"causal10_single_{variant}_seed_{seed}"


def run_one(variant: str, seed: int, new_seed: bool) -> None:
    summary = summary_path(variant, seed)
    if summary.exists():
        return

    group = group_dir(variant, seed, new_seed)
    attempt = 0
    while not summary.exists():
        attempt += 1
        if attempt > 40:
            raise RuntimeError(f"too many attempts for {variant} seed {seed}")
        cmd = [
            str(PYTHON),
            str(TRAINER),
            "--output-root", str(SCREEN),
            "--group-dir", str(group),
            "--variants", variant,
            "--seed", str(seed),
            "--max-train-steps", "7304",
            "--checkpoint-every-steps", "100",
            "--offline-cache",
            "--compact-cache-root", r"D:\merra2_mechanism_compact_cache",
        ]
        if (group / "group_progress.pt").exists():
            cmd.append("--resume")
        log(f"start {variant} seed {seed} attempt {attempt} (resume={cmd[-1] == '--resume'})")
        log_path = group.with_name(group.name + f".supervisor-{attempt}.log")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "code")
        env["PYTHONWARNINGS"] = "ignore"
        with log_path.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                cmd, stdout=handle, stderr=subprocess.STDOUT, env=env, check=False
            )
        if summary.exists():
            log(f"complete {variant} seed {seed} (exit {completed.returncode})")
            time.sleep(20)
            return
        log(f"failed {variant} seed {seed} attempt {attempt} (exit {completed.returncode}); retrying")
        time.sleep(30)


def main() -> int:
    log("supervisor started")
    variants = (
        "scsib_std_static_prior",
        "deterministic_topk_ste_static_prior",
        "soft_expected_static_prior",
    )
    # New seeds 7-10, then the five soft-existing seeds that make the soft
    # control a 10-seed arm as well.
    for seed in (20261129, 20261130, 20261131, 20261132):
        for variant in variants:
            run_one(variant, seed, new_seed=True)
    for seed in (20261123, 20261124, 20261125, 20261126, 20261127):
        run_one("soft_expected_static_prior", seed, new_seed=False)
    log("supervisor finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
