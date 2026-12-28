"""SC-SIB-FNO: stochastic context-conditioned spectral information bottleneck."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

_EXPORTS = {
    "CHANNEL_COUNT",
    "CONTEXT_DIM",
    "SCSIBFNO",
    "StandardFNO",
    "TrainConfig",
    "context_features",
    "exact_budget_probabilities",
}


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import train_merra2_scsib

    return getattr(train_merra2_scsib, name)


__all__ = sorted(_EXPORTS) + ["__version__"]
