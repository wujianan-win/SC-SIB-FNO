from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scsibfno.train_merra2_scsib import CHANNEL_COUNT
from scsibfno.train_merra2_v11_multimix import parser, run


class FakeProvider:
    def __init__(self, cache_root):
        self.cache_root = cache_root

    def authenticate(self, strategy):
        return None

    def iter_training_pairs(self, start, end, memory_only=True):
        value = np.ones((CHANNEL_COUNT, 8, 8), dtype=np.float32)
        yield value, value * 1.01, np.datetime64(f"{start}T04:30")


class SharedV11Tests(unittest.TestCase):
    def test_two_models_share_stream_but_write_independent_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = parser().parse_args(
                [
                    "--output-root",
                    str(root / "outputs"),
                    "--group-dir",
                    str(root / "group"),
                    "--mixes",
                    "0.1",
                    "0.2",
                    "--seed",
                    "17",
                    "--width",
                    "8",
                    "--depth",
                    "1",
                    "--modes-y",
                    "4",
                    "--modes-x",
                    "4",
                    "--context-rank",
                    "2",
                    "--batch-size",
                    "1",
                    "--max-train-steps",
                    "1",
                    "--max-eval-steps",
                    "1",
                    "--checkpoint-every-steps",
                    "1",
                ]
            )
            with patch(
                "scsibfno.train_merra2_v11_multimix.MERRA2OnDemand", FakeProvider
            ):
                result = run(args)

            self.assertEqual(set(result), {"010", "020"})
            for tag in ("010", "020"):
                output = (
                    root
                    / "outputs"
                    / f"merra2_scsib_v11_mix_{tag}_seed_17_2017_2022"
                )
                self.assertTrue((output / "latest.pt").exists())
                self.assertTrue((output / "validation_summary.json").exists())
            self.assertTrue((root / "group" / "group_complete.json").exists())
            checkpoint = torch.load(
                root / "group" / "group_progress.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertTrue(
                torch.equal(
                    checkpoint["cpu_rng_states"]["010"],
                    checkpoint["cpu_rng_states"]["020"],
                )
            )


if __name__ == "__main__":
    unittest.main()
