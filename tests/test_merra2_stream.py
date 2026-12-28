from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xarray as xr

from scsibfno.merra2_stream import (
    AEROSOL_VARIABLES,
    EAST_ASIA_BBOX,
    MODEL_LEVELS,
    PRODUCTS,
    SURFACE_VARIABLES,
    UPPER_AIR_VARIABLES,
    MERRA2OnDemand,
    build_link_manifest,
    dataset_to_training_array,
    granule_url,
    subset_dataset,
)


def synthetic_dataset(product_key: str) -> xr.Dataset:
    product = PRODUCTS[product_key]
    start = (
        np.datetime64("2020-01-01T01:30")
        if product_key == "asm"
        else np.datetime64("2020-01-01T00:30")
    )
    stop = (
        np.datetime64("2020-01-02T01:30")
        if product_key == "asm"
        else np.datetime64("2020-01-02T00:30")
    )
    times = np.arange(
        start,
        stop,
        np.timedelta64(1, "h") if product_key != "asm" else np.timedelta64(3, "h"),
    )
    lat = np.arange(-90.0, 90.5, 0.5)
    lon = np.arange(-180.0, 180.0, 0.625)
    dimensions = ("time", "lat", "lon")
    shape = (times.size, lat.size, lon.size)
    coords: dict[str, object] = {"time": times, "lat": lat, "lon": lon}
    if product_key == "asm":
        coords["lev"] = np.arange(1, 73)
        dimensions = ("time", "lev", "lat", "lon")
        shape = (times.size, 72, lat.size, lon.size)
    values = np.zeros(shape, dtype=np.float32)
    return xr.Dataset(
        {name: (dimensions, values) for name in product.variables}, coords=coords
    )


class MERRA2StreamTests(unittest.TestCase):
    def test_official_url(self) -> None:
        self.assertEqual(
            granule_url("aer", "2020-01-01"),
            "https://data.gesdisc.earthdata.nasa.gov/data/MERRA2/"
            "M2T1NXAER.5.12.4/2020/01/"
            "MERRA2_400.tavg1_2d_aer_Nx.20200101.nc4",
        )

    def test_full_manifest_count(self) -> None:
        manifest = build_link_manifest("2020-01-01", "2023-12-31")
        self.assertEqual(len(manifest), 1461 * 4)

    def test_production_stream_transition(self) -> None:
        self.assertIn("MERRA2_400.", granule_url("aer", "2017-01-01"))
        self.assertIn("MERRA2_400.", granule_url("aer", "2020-08-31"))
        self.assertIn("MERRA2_401.", granule_url("aer", "2020-09-01"))

    def test_2024_2025_stream_manifest(self) -> None:
        self.assertIn("MERRA2_400.", granule_url("aer", "2024-01-01"))
        self.assertIn("MERRA2_400.", granule_url("asm", "2025-12-31"))
        manifest = build_link_manifest("2024-01-01", "2025-12-31")
        self.assertEqual(len(manifest), 731 * 4)

    def test_subset_dimensions(self) -> None:
        aer = subset_dataset(synthetic_dataset("aer"), PRODUCTS["aer"])
        asm = subset_dataset(synthetic_dataset("asm"), PRODUCTS["asm"])
        self.assertEqual(aer.sizes["time"], 8)
        self.assertEqual(tuple(asm.lev.values), MODEL_LEVELS)
        self.assertEqual((float(aer.lon.min()), float(aer.lon.max())), (70.0, 150.0))
        self.assertEqual((float(aer.lat.min()), float(aer.lat.max())), (15.0, 60.0))

    def test_training_tensor_has_54_channels(self) -> None:
        subsets = [
            subset_dataset(synthetic_dataset(key), PRODUCTS[key])
            for key in ("aer", "flx", "slv", "asm")
        ]
        array = dataset_to_training_array(xr.merge(subsets, compat="override"))
        self.assertEqual(array.dims, ("time", "channel", "lat", "lon"))
        self.assertEqual(array.sizes["channel"], 54)
        self.assertEqual(array.dtype, np.float32)

    def test_cache_path_is_partitioned_by_product(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            provider = MERRA2OnDemand(directory, bbox=EAST_ASIA_BBOX)
            self.assertEqual(
                provider.cache_path("aer", "2020-01-01"),
                Path(directory).resolve() / "aer" / "20200101.nc",
            )

    def test_upper_air_request_can_be_time_chunked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            provider = MERRA2OnDemand(directory, bbox=EAST_ASIA_BBOX)
            _, params = provider.resolve_opendap_request(
                "asm", "2021-04-18", variables=("V",), time_range=(2, 3)
            )
            expression = params["dap4.ce"]
            self.assertIn("/V[2:1:3]", expression)
            self.assertIn("/time[2:1:3]", expression)

    def test_compact_cache_roundtrip_matches_streamed_day(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            provider = MERRA2OnDemand(directory, bbox=EAST_ASIA_BBOX)
            provider._filesystem = object()

            def fake_load(product, day):
                return (
                    subset_dataset(synthetic_dataset(product.key), product),
                    [f"fake://{product.key}/{day}"],
                )

            provider._load_product_subset = fake_load
            provider.prepare_day("2020-01-01")
            cached = provider.training_day("2020-01-01", prepare=True)
            streamed = provider.stream_training_day("2020-01-01")
            self.assertEqual(cached.dims, streamed.dims)
            self.assertEqual(cached.shape, streamed.shape)
            self.assertTrue(np.array_equal(cached.values, streamed.values))
            self.assertEqual(cached.sizes["channel"], 54)

    def test_stream_day_can_fetch_products_concurrently(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            provider = MERRA2OnDemand(directory, bbox=EAST_ASIA_BBOX)
            thread_ids: set[int] = set()
            lock = threading.Lock()

            def fake_stream(product, day):
                with lock:
                    thread_ids.add(threading.get_ident())
                time.sleep(0.03)
                return xr.Dataset(
                    {product.key: (("time",), np.array([1.0], dtype=np.float32))},
                    coords={"time": [np.datetime64("2020-01-01T01:30")]},
                )

            with patch.dict(os.environ, {"MERRA2_PRODUCT_WORKERS": "4"}):
                with patch.object(provider, "stream_product_day", fake_stream):
                    merged = provider.stream_day("2020-01-01")

            self.assertEqual(set(merged.data_vars), set(PRODUCTS))
            self.assertGreaterEqual(len(thread_ids), 2)


if __name__ == "__main__":
    unittest.main()
