"""Data-free smoke test for the SC-SIB-FNO forward pass and gate summary."""

from __future__ import annotations

import json

import torch

from scsibfno import CHANNEL_COUNT, SCSIBFNO


def main() -> None:
    torch.manual_seed(0)
    model = SCSIBFNO(
        width=8,
        depth=1,
        modes_y=4,
        modes_x=4,
        context_rank=2,
        budget_ratio=0.30,
        temperature=0.20,
        gate_mode="stochastic",
        standardize_gate_logits=True,
        use_energy_update=False,
    ).eval()
    x = torch.randn(2, CHANNEL_COUNT, 16, 32)
    context = torch.randn(2, 8)
    with torch.no_grad():
        prediction, stats = model(x, context, sample_gates=False)
    print(
        json.dumps(
            {
                "input_shape": list(x.shape),
                "output_shape": list(prediction.shape),
                "context_shape": list(context.shape),
                "expected_retention": float(stats["retention"]),
                "mean_gate_entropy": float(stats["entropy"]),
                "mean_kl": float(stats["kl"]),
                "parameters": sum(p.numel() for p in model.parameters()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
