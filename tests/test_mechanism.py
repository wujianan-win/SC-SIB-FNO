from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import xarray as xr

from scsibfno.train_merra2_scsib import CHANNEL_COUNT
from scsibfno.train_merra2_mechanism import VARIANT_SPECS, parser, run
from scsibfno.evaluate_merra2_mechanism import (
    STOCHASTIC_VARIANTS,
    evaluate,
    parser as evaluation_parser,
)
from scsibfno.calibrate_merra2_mechanism import calibrate, parser as calibration_parser
from scsibfno.summarize_merra2_mechanism import parser as summary_parser
from scsibfno.summarize_merra2_mechanism import summarize
from scsibfno.block_bootstrap_merra2_mechanism import analyze, parser as bootstrap_parser
from scsibfno.stratify_merra2_mechanism import analyze as stratify, parser as stratify_parser
from scsibfno.rollout_merra2_mechanism import evaluate_rollout, parser as rollout_parser
from scsibfno.merge_merra2_mechanism_evaluations import merge as merge_evaluations


class FakeProvider:
    def __init__(self, cache_root):
        self.cache_root = cache_root

    def authenticate(self, strategy):
        return None

    def iter_training_pairs(self, start, end, memory_only=True):
        value = np.ones((CHANNEL_COUNT, 8, 8), dtype=np.float32)
        yield value, value * 1.01, np.datetime64(f"{start}T04:30")


class FakeRolloutProvider:
    def __init__(self, cache_root):
        self.cache_root = cache_root

    def authenticate(self, strategy):
        return None

    def stream_training_day(self, day):
        value = np.ones((8, CHANNEL_COUNT, 8, 8), dtype=np.float32)
        times = np.arange(
            np.datetime64(f"{day}T01:30"),
            np.datetime64(f"{day}T01:30") + np.timedelta64(24, "h"),
            np.timedelta64(3, "h"),
        )
        return xr.DataArray(
            value,
            dims=("time", "channel", "lat", "lon"),
            coords={"time": times},
        )

    def training_day(self, day, prepare=True):
        return self.stream_training_day(day)


class FakeSequenceProvider(FakeProvider):
    """Yields consecutive targets so a mid-training resume can continue."""

    def iter_training_pairs(self, start, end, memory_only=True):
        value = np.ones((CHANNEL_COUNT, 8, 8), dtype=np.float32)
        day = np.datetime64(start)
        for hour in (4, 7):
            yield (
                value,
                value * 1.01,
                day + np.timedelta64(hour, "h") + np.timedelta64(30, "m"),
            )


class MechanismTests(unittest.TestCase):
    def test_evaluation_merge_appends_aligned_variant(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = {
                "seed": 1,
                "validation_start": "2022-01-01",
                "validation_end": "2022-12-31",
                "samples": 4,
                "batches": 1,
                "last_target_time": "2022-01-01T04:30",
                "variants": {"scsib": {"expected": {"nrmse": 1.0}}},
                "per_batch": {
                    "targets": [{"last_target_time": "2022-01-01T04:30"}],
                    "variants": {
                        "scsib": {
                            "expected": [{"squared_error": 1.0}],
                            "hard_single": [{"squared_error": 1.0}],
                            "hard_ensemble": [{"squared_error": 1.0}],
                        }
                    },
                },
            }
            added = {
                **base,
                "variants": {
                    "scsib_std": {"expected": {"nrmse": 0.9}},
                    "deterministic_test": {"expected": {"nrmse": 0.95}},
                },
                "per_batch": {
                    "targets": base["per_batch"]["targets"],
                    "variants": {
                        "scsib_std": {
                            "expected": [{"squared_error": 0.9}],
                            "hard_single": [{"squared_error": 0.9}],
                            "hard_ensemble": [{"squared_error": 0.9}],
                        },
                        "deterministic_test": {
                            "expected": [{"squared_error": 0.95}],
                            "hard_single": [],
                            "hard_ensemble": [],
                        },
                    },
                },
            }
            base_path = root / "base.json"
            added_path = root / "added.json"
            output = root / "merged.json"
            base_path.write_text(json.dumps(base), encoding="utf-8")
            added_path.write_text(json.dumps(added), encoding="utf-8")
            merged = merge_evaluations(base_path, [added_path], output)
            self.assertEqual(
                set(merged["variants"]),
                {"scsib", "scsib_std", "deterministic_test"},
            )
            self.assertEqual(
                set(merged["per_batch"]["variants"]),
                {"scsib", "scsib_std", "deterministic_test"},
            )
            self.assertTrue(output.exists())

            bad = json.loads(json.dumps(added))
            bad["per_batch"]["targets"][0]["last_target_time"] = "2022-01-02"
            bad_path = root / "bad.json"
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                merge_evaluations(base_path, [bad_path], root / "bad_merge.json")

    def test_all_variants_share_stream_and_write_independent_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = parser().parse_args(
                [
                    "--output-root",
                    str(root / "outputs"),
                    "--group-dir",
                    str(root / "group"),
                    "--variants",
                    *VARIANT_SPECS,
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
            with patch("scsibfno.train_merra2_mechanism.MERRA2OnDemand", FakeProvider):
                result = run(args)

            self.assertEqual(set(result), set(VARIANT_SPECS))
            for variant in VARIANT_SPECS:
                output = root / "outputs" / f"mechanism_{variant}_seed_17_2017_2022"
                self.assertTrue((output / "latest.pt").exists())
                self.assertTrue((output / "validation_summary.json").exists())
                summary = torch.load(
                    output / "latest.pt", map_location="cpu", weights_only=False
                )
                self.assertEqual(summary["config"]["variant"], variant)
                self.assertEqual(summary["config"]["objective"], "v1")
            self.assertTrue((root / "group" / "group_complete.json").exists())
            checkpoint = torch.load(
                root / "group" / "group_progress.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(checkpoint["phase"], "train_complete")
            self.assertEqual(checkpoint["step"], 1)
            self.assertEqual(set(checkpoint["models"]), set(VARIANT_SPECS))
            # Both stochastic variants consume the same gate/dropout draws;
            # both non-stochastic variants consume only dropout draws.
            self.assertTrue(
                torch.equal(
                    checkpoint["cpu_rng_states"]["scsib"],
                    checkpoint["cpu_rng_states"]["scsib_no_context_prior"],
                )
            )
            self.assertTrue(
                torch.equal(
                    checkpoint["cpu_rng_states"]["deterministic_topk"],
                    checkpoint["cpu_rng_states"]["fno"],
                )
            )

            eval_args = evaluation_parser().parse_args(
                [
                    "--output-root",
                    str(root / "outputs"),
                    "--seed",
                    "17",
                    "--samples",
                    "2",
                    "--batch-size",
                    "1",
                    "--max-batches",
                    "1",
                    "--per-batch",
                    "--variants",
                    *VARIANT_SPECS,
                ]
            )
            with patch("scsibfno.evaluate_merra2_mechanism.MERRA2OnDemand", FakeProvider):
                evaluated = evaluate(eval_args)
            self.assertEqual(evaluated["batches"], 1)
            self.assertEqual(set(evaluated["variants"]), set(VARIANT_SPECS))
            self.assertEqual(
                set(evaluated["per_batch"]), {"targets", "variants"}
            )
            self.assertEqual(len(evaluated["per_batch"]["targets"]), 1)
            for variant in VARIANT_SPECS:
                entry = evaluated["variants"][variant]
                self.assertIn("expected", entry)
                self.assertTrue(entry["expected"]["nrmse"] >= 0.0)
                if variant in STOCHASTIC_VARIANTS:
                    self.assertIsNotNone(entry["hard_single"])
                    self.assertIsNotNone(entry["hard_ensemble"])
                    self.assertEqual(
                        len(evaluated["per_batch"]["variants"][variant]["hard_single"]),
                        1,
                    )
                else:
                    self.assertIsNone(entry["hard_single"])
                    self.assertIsNone(entry["hard_ensemble"])

            calibration_args = calibration_parser().parse_args(
                [
                    "--output-root",
                    str(root / "outputs"),
                    "--seed",
                    "17",
                    "--ensemble-samples",
                    "2",
                    "--batch-size",
                    "1",
                    "--max-batches",
                    "1",
                    "--variants",
                    "scsib",
                    "scsib_no_context_prior",
                ]
            )
            with patch("scsibfno.calibrate_merra2_mechanism.MERRA2OnDemand", FakeProvider):
                calibrated = calibrate(calibration_args)
            self.assertEqual(calibrated["batches"], 1)
            for variant in ("scsib", "scsib_no_context_prior"):
                calibration_entry = calibrated["variants"][variant]
                self.assertEqual(
                    calibration_entry["elements"], CHANNEL_COUNT * 8 * 8
                )
                self.assertGreaterEqual(calibration_entry["coverage_90"], 0.0)
                self.assertLessEqual(calibration_entry["coverage_90"], 1.0)
                self.assertGreaterEqual(calibration_entry["crps"], 0.0)

            evaluation_path = (
                root / "outputs" / "mechanism_evaluation_seed_17_k2.json"
            )
            evaluation_path.write_text(
                json.dumps(evaluated), encoding="utf-8"
            )
            summary_args = summary_parser().parse_args(
                [
                    "--output-root",
                    str(root / "outputs"),
                    "--seeds",
                    "17",
                    "--variants",
                    *VARIANT_SPECS,
                    "--evaluation-samples",
                    "2",
                ]
            )
            summary_result = summarize(summary_args)
            self.assertEqual(
                summary_result["aggregates"]["scsib"]["expected"]["nrmse"]["n"],
                1,
            )
            self.assertEqual(
                summary_result["aggregates"]["scsib"]["hard_single"]["nrmse"]["n"],
                1,
            )
            for variant in VARIANT_SPECS:
                self.assertIn(variant, summary_result["markdown_table"])

            bootstrap_args = bootstrap_parser().parse_args(
                [
                    "--evaluation",
                    str(evaluation_path),
                    "--baseline",
                    "deterministic_topk",
                    "--variants",
                    "scsib",
                    "scsib_no_context_prior",
                    "--modes",
                    "expected",
                    "hard_ensemble",
                    "--metrics",
                    "nrmse",
                    "--block-batches",
                    "1",
                    "--bootstrap",
                    "10",
                ]
            )
            bootstrapped = analyze(bootstrap_args)
            self.assertEqual(bootstrapped["batches"], 1)
            for variant in ("scsib", "scsib_no_context_prior"):
                for mode in ("expected", "hard_ensemble"):
                    comparison = bootstrapped["comparisons"][variant][mode][
                        "nrmse"
                    ]
                    self.assertEqual(comparison["bootstrap_replicates"], 10)
                    self.assertTrue(
                        0.0 <= comparison["prob_variant_better"] <= 1.0
                    )

            stratify_args = stratify_parser().parse_args(
                [
                    "--evaluation",
                    str(evaluation_path),
                    "--threshold",
                    "-1",
                    "--variants",
                    *VARIANT_SPECS,
                    "--modes",
                    "expected",
                    "--metrics",
                    "nrmse",
                ]
            )
            stratified = stratify(stratify_args)
            self.assertEqual(stratified["event_batches"], 1)
            self.assertEqual(stratified["non_event_batches"], 0)
            self.assertEqual(
                stratified["variants"]["scsib"]["expected"]["event"]["batches"],
                1,
            )

            rollout_args = rollout_parser().parse_args(
                [
                    "--output-root",
                    str(root / "outputs"),
                    "--seed",
                    "17",
                    "--variants",
                    *VARIANT_SPECS,
                    "--horizon",
                    "2",
                    "--max-days",
                    "1",
                    "--validation-start",
                    "2022-01-01",
                    "--validation-end",
                    "2022-01-03",
                ]
            )
            with patch("scsibfno.rollout_merra2_mechanism.MERRA2OnDemand", FakeRolloutProvider):
                rolled = evaluate_rollout(rollout_args)
            self.assertEqual(rolled["starts"], 1)
            self.assertEqual(rolled["horizon_steps"], 2)
            for variant in VARIANT_SPECS:
                self.assertEqual(
                    set(rolled["variants"][variant]["metrics_by_step"]),
                    {"1", "2"},
                )
                self.assertTrue(
                    rolled["variants"][variant]["metrics_by_step"]["1"][
                        "nrmse"
                    ]
                    >= 0.0
                )

    def test_group_checkpoint_resumes_mid_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            common = [
                "--output-root",
                str(root / "outputs"),
                "--group-dir",
                str(root / "group"),
                "--variants",
                "scsib",
                "--seed",
                "18",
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
                "--max-eval-steps",
                "1",
                "--checkpoint-every-steps",
                "1",
            ]
            first = parser().parse_args(common + ["--max-train-steps", "1"])
            with patch(
                "scsibfno.train_merra2_mechanism.MERRA2OnDemand", FakeSequenceProvider
            ):
                run(first)

            output = root / "outputs" / "mechanism_scsib_seed_18_2017_2022"
            (output / "validation_summary.json").unlink()
            checkpoint_path = root / "group" / "group_progress.pt"
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            checkpoint["phase"] = "train"
            torch.save(checkpoint, checkpoint_path)

            second = parser().parse_args(
                common
                + ["--max-train-steps", "2", "--resume"]
            )
            with patch(
                "scsibfno.train_merra2_mechanism.MERRA2OnDemand", FakeSequenceProvider
            ):
                run(second)

            resumed = torch.load(
                root / "group" / "group_progress.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(resumed["phase"], "train_complete")
            self.assertEqual(resumed["step"], 2)
            latest = torch.load(
                output / "latest.pt", map_location="cpu", weights_only=False
            )
            train_metrics = latest["history"][0]["train"]
            self.assertEqual(train_metrics["steps"], 2)
            self.assertEqual(train_metrics["resumed_from_step"], 1)
            self.assertEqual(train_metrics["steps_this_run"], 1)


if __name__ == "__main__":
    unittest.main()
