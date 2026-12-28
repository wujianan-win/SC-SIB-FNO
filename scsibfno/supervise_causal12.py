"""Detached supervisor for the 12-seed causal extension (seeds 20261133-20261134)."""

from __future__ import annotations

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
STATUS = ANA / "causal12_supervisor_status.txt"
SEEDS = (20261133, 20261134)
VARIANTS = (
    "scsib_std_static_prior",
    "deterministic_topk_ste_static_prior",
    "soft_expected_static_prior",
)


def log(message: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def summary_path(variant: str, seed: int) -> Path:
    return SCREEN / f"mechanism_{variant}_seed_{seed}_2017_2022" / "validation_summary.json"


def group_dir(variant: str, seed: int) -> Path:
    return SCREEN / f"causal12_single_{variant}_seed_{seed}"


def run_one(variant: str, seed: int) -> None:
    summary = summary_path(variant, seed)
    if summary.exists():
        return
    group = group_dir(variant, seed)
    attempt = 0
    while not summary.exists():
        attempt += 1
        if attempt > 30:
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
    log("causal12 extension supervisor started")
    for seed in SEEDS:
        for variant in VARIANTS:
            run_one(variant, seed)
    log("causal12 extension supervisor finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
