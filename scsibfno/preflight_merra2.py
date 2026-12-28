"""Fetch one MERRA-2 day and verify the training tensor without saving raw data."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from .merra2_stream import MERRA2OnDemand
from .train_merra2_scsib import CHANNEL_COUNT, transform_fields


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="2022-01-01")
    parser.add_argument("--cache-root")
    args = parser.parse_args(argv)

    cache_root = (
        Path(args.cache_root).resolve()
        if args.cache_root
        else Path.cwd() / "preflight_no_raw_cache"
    )
    provider = MERRA2OnDemand(cache_root)
    if os.environ.get("EARTHDATA_TOKEN") or (
        os.environ.get("EARTHDATA_USERNAME") and os.environ.get("EARTHDATA_PASSWORD")
    ):
        strategy = "environment"
    else:
        strategy = "netrc"
    provider.authenticate(strategy=strategy)
    array = provider.stream_training_day(args.date)
    values = transform_fields(np.asarray(array.values))
    expected = (
        array.sizes.get("time") == 8
        and array.sizes.get("channel") == CHANNEL_COUNT
        and array.sizes.get("lat") == 91
        and array.sizes.get("lon") == 129
    )
    result = {
        "date": args.date,
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "dims": list(array.dims),
        "channels": int(array.sizes.get("channel", -1)),
        "time_steps": int(array.sizes.get("time", -1)),
        "lat": int(array.sizes.get("lat", -1)),
        "lon": int(array.sizes.get("lon", -1)),
        "transformed_finite": bool(np.isfinite(values).all()),
        "expected_shape": bool(expected),
    }
    print(json.dumps(result, indent=2), flush=True)
    if not expected or not np.isfinite(values).all():
        raise SystemExit("preflight failed: unexpected tensor shape or non-finite values")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
