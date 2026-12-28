from __future__ import annotations

import unittest

import numpy as np
import torch

from scsibfno.train_merra2_scsib import (
    CHANNEL_COUNT,
    SCSIBFNO,
    StandardFNO,
    context_features,
    evaluate,
    exact_budget_probabilities,
    latitude_channel_weighted_mse,
    latitude_weighted_dust_mse,
    transform_fields,
    v11_dust_aware_combined_mse,
)


class SCSIBFNOTests(unittest.TestCase):
    def test_exact_expected_budget(self) -> None:
        score = torch.randn(3, 4, 8, 5)
        probability = exact_budget_probabilities(score, 0.30, 0.20)
        expected = probability.flatten(1).mean(1)
        self.assertTrue(torch.allclose(expected, torch.full_like(expected, 0.30), atol=1e-5))

    def test_forward_and_backward(self) -> None:
        model = SCSIBFNO(width=8, depth=2, modes_y=4, modes_x=4, context_rank=2)
        x = torch.randn(2, CHANNEL_COUNT, 12, 16)
        times = [np.datetime64("2020-01-01T04:30"), np.datetime64("2020-06-01T07:30")]
        context = context_features(x, times)
        prediction, stats = model(x, context)
        loss = prediction.square().mean() + 1e-3 * stats["kl"]
        loss.backward()
        self.assertEqual(prediction.shape, x.shape)
        self.assertAlmostEqual(float(stats["retention"].detach()), 0.30, places=5)
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_fixed_transform(self) -> None:
        raw = np.ones((CHANNEL_COUNT, 3, 4), dtype=np.float32)
        transformed = transform_fields(raw)
        self.assertEqual(transformed.shape, raw.shape)
        self.assertTrue(np.isfinite(transformed).all())

    def test_latitude_channel_weighted_loss(self) -> None:
        target = torch.zeros(2, CHANNEL_COUNT, 12, 16)
        prediction = torch.ones_like(target)
        loss = latitude_channel_weighted_mse(prediction, target, dust_weight=2.0)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(loss), 1.0, places=5)

    def test_v11_zero_mix_is_exactly_v1_mse(self) -> None:
        target = torch.randn(2, CHANNEL_COUNT, 12, 16)
        prediction = target + 0.2 * torch.randn_like(target)
        combined, global_mse, _ = v11_dust_aware_combined_mse(
            prediction, target, dust_mix=0.0
        )
        self.assertTrue(torch.equal(combined, global_mse))
        self.assertTrue(torch.equal(combined, torch.nn.functional.mse_loss(prediction, target)))

    def test_v11_dust_mix_emphasizes_dust_error(self) -> None:
        target = torch.zeros(1, CHANNEL_COUNT, 12, 16)
        prediction = torch.zeros_like(target)
        prediction[:, 3] = 2.0
        prediction[:, 8] = 2.0
        combined, global_mse, dust_mse = v11_dust_aware_combined_mse(
            prediction, target, dust_mix=0.2
        )
        self.assertGreater(float(dust_mse), float(global_mse))
        self.assertGreater(float(combined), float(global_mse))

    def test_latitude_weighted_dust_loss_ignores_non_dust_channels(self) -> None:
        target = torch.zeros(1, CHANNEL_COUNT, 12, 16)
        prediction = torch.zeros_like(target)
        prediction[:, 20] = 10.0
        self.assertEqual(float(latitude_weighted_dust_mse(prediction, target)), 0.0)

    def test_v11_rejects_invalid_mix(self) -> None:
        value = torch.zeros(1, CHANNEL_COUNT, 4, 4)
        with self.assertRaises(ValueError):
            v11_dust_aware_combined_mse(value, value, dust_mix=1.1)

    def test_evaluation_reports_dust_and_latitude_metrics(self) -> None:
        class OnePairProvider:
            def iter_training_pairs(self, start, end, memory_only=True):
                value = np.ones((CHANNEL_COUNT, 6, 8), dtype=np.float32)
                yield value, value, np.datetime64("2022-01-01T04:30")

        class IdentityModel(torch.nn.Module):
            def forward(self, x, context):
                zero = x.new_tensor(0.0)
                one = x.new_tensor(1.0)
                return x, {"retention": one, "kl": zero}

        metrics = evaluate(
            IdentityModel(),
            OnePairProvider(),
            "2022-01-01",
            "2022-01-01",
            batch_size=1,
            max_steps=1,
            device=torch.device("cpu"),
        )
        self.assertEqual(metrics["latitude_weighted_rmse"], 0.0)
        self.assertEqual(metrics["dust"]["DUEXTTAU"]["rmse"], 0.0)
        self.assertEqual(metrics["dust"]["DUSMASS"]["rmse"], 0.0)

    def test_deterministic_topk_ste_trains_the_context_prior(self) -> None:
        torch.manual_seed(9)
        model = SCSIBFNO(
            width=8,
            depth=1,
            modes_y=2,
            modes_x=3,
            context_rank=2,
            gate_mode="deterministic_topk_ste",
            standardize_gate_logits=True,
            use_energy_update=False,
        ).eval()
        x = torch.randn(2, CHANNEL_COUNT, 12, 16)
        times = [
            np.datetime64("2020-01-01T04:30"),
            np.datetime64("2020-06-01T07:30"),
        ]
        context = context_features(x, times)
        first, _ = model(x, context)
        second, _ = model(x, context)
        self.assertTrue(torch.allclose(first, second))
        first.square().mean().backward()
        spectral = model.blocks[0].spectral
        priorities = (
            spectral.base_prior,
            spectral.context_basis,
            spectral.context_encoder[0].weight,
        )
        for parameter in priorities:
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0)

    def test_soft_expected_control_is_deterministic_and_trains_prior(self) -> None:
        torch.manual_seed(13)
        model = SCSIBFNO(
            width=8,
            depth=1,
            modes_y=2,
            modes_x=3,
            context_rank=2,
            gate_mode="soft_expected",
            standardize_gate_logits=True,
            use_energy_update=False,
        ).eval()
        x = torch.randn(2, CHANNEL_COUNT, 12, 16)
        times = [
            np.datetime64("2020-01-01T04:30"),
            np.datetime64("2020-06-01T07:30"),
        ]
        context = context_features(x, times)
        first, _ = model(x, context)
        second, _ = model(x, context)
        self.assertTrue(torch.allclose(first, second))
        first.square().mean().backward()
        spectral = model.blocks[0].spectral
        for parameter in (
            spectral.base_prior,
            spectral.context_basis,
            spectral.context_encoder[0].weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0)

    def test_standard_fno_is_deterministic_and_gate_free(self) -> None:
        torch.manual_seed(11)
        model = StandardFNO(
            width=8, depth=2, modes_y=3, modes_x=4
        ).eval()
        x = torch.randn(2, CHANNEL_COUNT, 12, 16)
        times = [
            np.datetime64("2020-01-01T04:30"),
            np.datetime64("2020-06-01T07:30"),
        ]
        context = context_features(x, times)
        first, stats1 = model(x, context)
        second, stats2 = model(x, context)
        self.assertEqual(first.shape, x.shape)
        self.assertTrue(torch.allclose(first, second))
        self.assertEqual(float(stats1["retention"].detach()), 1.0)
        self.assertEqual(float(stats1["kl"].detach()), 0.0)
        self.assertEqual(float(stats1["entropy"].detach()), 0.0)
        self.assertTrue(torch.allclose(stats1["kl"], stats2["kl"]))
        first.square().mean().backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_stochastic_eval_gates_produce_an_ensemble(self) -> None:
        torch.manual_seed(7)
        model = SCSIBFNO(
            width=8, depth=2, modes_y=4, modes_x=4, context_rank=2
        ).eval()
        x = torch.randn(1, CHANNEL_COUNT, 12, 16)
        times = [np.datetime64("2020-01-01T04:30")]
        context = context_features(x, times)
        first, _ = model(x, context, sample_gates=True)
        second, _ = model(x, context, sample_gates=True)
        self.assertFalse(torch.equal(first, second))

    def test_standardized_gate_logits_are_finite_and_active(self) -> None:
        torch.manual_seed(11)
        plain = SCSIBFNO(
            width=8, depth=2, modes_y=4, modes_x=4, context_rank=2
        ).eval()
        standardized = SCSIBFNO(
            width=8,
            depth=2,
            modes_y=4,
            modes_x=4,
            context_rank=2,
            standardize_gate_logits=True,
        ).eval()
        standardized.load_state_dict(plain.state_dict())
        x = torch.randn(2, CHANNEL_COUNT, 12, 16)
        times = [
            np.datetime64("2020-01-01T04:30"),
            np.datetime64("2020-06-01T07:30"),
        ]
        context = context_features(x, times)
        prediction, stats = standardized(x, context)
        _, plain_stats = plain(x, context)
        self.assertTrue(torch.isfinite(prediction).all())
        self.assertAlmostEqual(float(stats["retention"]), 0.30, places=5)
        self.assertTrue(torch.isfinite(stats["entropy"]))
        self.assertGreater(
            abs(float(stats["entropy"] - plain_stats["entropy"])), 1.0e-7
        )

    def test_static_prior_control_has_prior_only_gate(self) -> None:
        torch.manual_seed(13)
        model = SCSIBFNO(
            width=8,
            depth=2,
            modes_y=4,
            modes_x=4,
            context_rank=2,
            standardize_gate_logits=True,
            use_energy_update=False,
        ).eval()
        x = torch.randn(1, CHANNEL_COUNT, 12, 16)
        times = [np.datetime64("2020-01-01T04:30")]
        context = context_features(x, times)
        prediction, stats = model(x, context)
        self.assertTrue(torch.isfinite(prediction).all())
        self.assertAlmostEqual(float(stats["retention"]), 0.30, places=5)
        self.assertAlmostEqual(float(stats["kl"]), 0.0, places=6)
        self.assertTrue(torch.isfinite(stats["entropy"]))
        first, _ = model(x, context, sample_gates=True)
        second, _ = model(x, context, sample_gates=True)
        self.assertFalse(torch.equal(first, second))

    def test_fno_all_gate_and_no_context_lift(self) -> None:
        model = SCSIBFNO(
            width=8,
            depth=2,
            modes_y=4,
            modes_x=4,
            context_rank=2,
            gate_mode="all",
            use_context_prior=False,
            use_context_in_lift=False,
        ).eval()
        x = torch.randn(1, CHANNEL_COUNT, 12, 16)
        times = [np.datetime64("2020-01-01T04:30")]
        prediction, stats = model(x, context_features(x, times))
        self.assertEqual(prediction.shape, x.shape)
        self.assertAlmostEqual(float(stats["retention"]), 1.0, places=6)
        self.assertAlmostEqual(float(stats["kl"]), 0.0, places=6)

    def test_deterministic_topk_respects_budget(self) -> None:
        model = SCSIBFNO(
            width=8,
            depth=1,
            modes_y=4,
            modes_x=4,
            context_rank=2,
            gate_mode="deterministic_topk",
        ).eval()
        x = torch.randn(2, CHANNEL_COUNT, 12, 16)
        times = [
            np.datetime64("2020-01-01T04:30"),
            np.datetime64("2020-01-01T07:30"),
        ]
        _, stats = model(x, context_features(x, times))
        self.assertAlmostEqual(float(stats["retention"]), 0.30, places=2)


if __name__ == "__main__":
    unittest.main()
