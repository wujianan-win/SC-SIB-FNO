"""Train the 5-seed attention U-Net strong baseline after the matched FNO runs."""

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
STATUS = ANA / "attention_unet_training_status.txt"
SEEDS = (20261123, 20261124, 20261125, 20261126, 20261127)
VARIANT = "attention_unet"


def log(message: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def summary_path(variant: str, seed: int) -> Path:
    return SCREEN / f"mechanism_{variant}_seed_{seed}_2017_2022" / "validation_summary.json"


def run_one(seed: int) -> None:
    summary = summary_path(VARIANT, seed)
    if summary.exists():
        return
    group = SCREEN / f"attention_unet_seed_{seed}"
    attempt = 0
    while not summary.exists():
        attempt += 1
        if attempt > 20:
            raise RuntimeError(f"too many attempts for attention_unet seed {seed}")
        cmd = [
            str(PYTHON),
            str(TRAINER),
            "--output-root", str(SCREEN),
            "--group-dir", str(group),
            "--variants", VARIANT,
            "--seed", str(seed),
            "--width", "64",
            "--depth", "4",
            "--max-train-steps", "7304",
            "--checkpoint-every-steps", "100",
            "--offline-cache",
            "--compact-cache-root", r"D:\merra2_mechanism_compact_cache",
        ]
        if (group / "group_progress.pt").exists():
            cmd.append("--resume")
        log(f"start {VARIANT} seed {seed} attempt {attempt} (resume={cmd[-1] == '--resume'})")
        log_path = group.with_name(group.name + f".supervisor-{attempt}.log")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "code")
        env["PYTHONWARNINGS"] = "ignore"
        with log_path.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                cmd, stdout=handle, stderr=subprocess.STDOUT, env=env, check=False
            )
        if summary.exists():
            log(f"complete {VARIANT} seed {seed} (exit {completed.returncode})")
            time.sleep(20)
            return
        log(f"failed {VARIANT} seed {seed} attempt {attempt} (exit {completed.returncode}); retrying")
        time.sleep(30)


def main() -> int:
    log("attention U-Net supervisor waiting for matched FNO")
    while not all(summary_path("fno", seed).exists() for seed in SEEDS):
        time.sleep(30)
    log("matched FNO available; attention U-Net training started")
    for seed in SEEDS:
        run_one(seed)
    log("attention U-Net supervisor finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
