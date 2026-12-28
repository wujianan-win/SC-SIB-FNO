"""Command-line dispatcher for the SC-SIB-FNO research pipeline."""

from __future__ import annotations

import argparse
import runpy
import sys

COMMANDS = {
    "train": "train_merra2_mechanism",
    "evaluate": "evaluate_merra2_mechanism",
    "rollout": "rollout_merra2_mechanism",
    "diagnose-gates": "diagnose_merra2_mechanism_gates",
    "summarize": "summarize_merra2_mechanism",
    "bootstrap": "block_bootstrap_merra2_mechanism",
    "calibrate": "calibrate_merra2_mechanism",
    "stratify": "stratify_merra2_mechanism",
    "preflight": "preflight_merra2",
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "SC-SIB-FNO research CLI. Arguments after the command are passed to "
            "the corresponding module; use --help after a command for its options."
        )
    )
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    namespace = parser.parse_args(argv)
    module = f"scsibfno.{COMMANDS[namespace.command]}"
    sys.argv = [module, *namespace.args]
    runpy.run_module(module, run_name="__main__")
