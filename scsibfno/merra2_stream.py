"""On-demand MERRA-2 access and compact training-cache preparation.

The original MERRA-2 granules are not mirrored locally.  A training process
asks for one day at a time; this module discovers each cloud granule through
NASA's Common Metadata Repository (CMR), then streams only the requested
variables, times, levels and geographic window.  Transient Cloud OPeNDAP
failures are retried with bounded exponential backoff; permanent HTTP errors
still raise immediately.

Authentication is handled by ``earthaccess``.  Run ``login`` once yourself or
provide a standard Earthdata ``_netrc``/environment configuration.  Passwords
are never accepted as command-line arguments by this module.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import socket
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import xarray as xr
import urllib3.util.connection as _urllib3_connection

# This machine reaches the Earthdata URS and data endpoints over IPv4, while
# the IPv6 path can stall in TCP/SSL.  Prefer IPv4 for requests/urllib3 unless
# explicitly disabled (set MERRA2_FORCE_IPV4=0 on an IPv6-only host).
if os.environ.get("MERRA2_FORCE_IPV4", "1") != "0":
    _urllib3_connection.allowed_gai_family = lambda: socket.AF_INET


MERRA2_BASE_URL = "https://data.gesdisc.earthdata.nasa.gov/data/MERRA2"
MERRA2_CLOUD_ORIGIN = "https://data.gesdisc.earthdata.nasa.gov/"
MERRA2_VERSION = "5.12.4"
SUPPORTED_START = date(2017, 1, 1)
# Offline compact caches can be evaluated for later clean test years.  Online
# stream discovery for 2024+ additionally needs an extended CMR stream manifest.
SUPPORTED_END = date(2025, 12, 31)
STREAM_MANIFEST_2023_END = date(2023, 12, 31)
EAST_ASIA_BBOX = (70.0, 15.0, 150.0, 60.0)  # west, south, east, north
MODEL_LEVELS = (72, 68, 63, 60, 56, 53, 51, 48, 45)
THREE_HOURLY_HOURS = (1, 4, 7, 10, 13, 16, 19, 22)

AEROSOL_VARIABLES = (
    "TOTEXTTAU",  # AOD
    "TOTSCATAU",  # TSAOD
    "SUEXTTAU",   # SUAOD
    "DUEXTTAU",   # DUAOD
    "BCEXTTAU",   # BCAOD
    "OCEXTTAU",   # OCAOD
    "SSEXTTAU",   # SSAOD
    "SO4SMASS",   # SUSMC
    "DUSMASS",    # DUSMC
    "BCSMASS",    # BCSMC
    "OCSMASS",    # OCSMC
    "SSSMASS",    # SSSMC
)
SURFACE_VARIABLES = ("QLML", "TLML", "ULML", "VLML", "SLP", "PRECTOT")
FLUX_VARIABLES = ("QLML", "TLML", "ULML", "VLML", "PRECTOT")
SINGLE_LEVEL_VARIABLES = ("SLP",)
UPPER_AIR_VARIABLES = ("QV", "T", "U", "V")


@dataclass(frozen=True)
class Product:
    key: str
    collection: str
    concept_id: str
    file_tag: str
    variables: tuple[str, ...]
    levels: tuple[int, ...] = ()


PRODUCTS: Mapping[str, Product] = {
    "aer": Product(
        "aer",
        "M2T1NXAER",
        "C1276812830-GES_DISC",
        "tavg1_2d_aer_Nx",
        AEROSOL_VARIABLES,
    ),
    "flx": Product(
        "flx",
        "M2T1NXFLX",
        "C1276812838-GES_DISC",
        "tavg1_2d_flx_Nx",
        FLUX_VARIABLES,
    ),
    "slv": Product(
        "slv",
        "M2T1NXSLV",
        "C1276812863-GES_DISC",
        "tavg1_2d_slv_Nx",
        SINGLE_LEVEL_VARIABLES,
    ),
    "asm": Product(
        "asm",
        "M2T3NVASM",
        "C1276812925-GES_DISC",
        "tavg3_3d_asm_Nv",
        UPPER_AIR_VARIABLES,
        MODEL_LEVELS,
    ),
}


def default_compact_cache_root(output_root: str | Path) -> Path:
    """Shared compact-cache root for the line-A experiment.

    The cache stores the same daily product subsets that the online path
    already prepares; it is not the raw global MERRA-2 archive.  A shared root
    avoids downloading the five-year training stream three times (once per
    seed).  Override with ``MERRA2_COMPACT_CACHE_ROOT``; if the machine has no
    D: drive, fall back to a directory under the output root.
    """
    configured = os.environ.get("MERRA2_COMPACT_CACHE_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    d_drive = Path("D:/")
    if d_drive.exists():
        return (d_drive / "merra2_mechanism_compact_cache").resolve()
    return (Path(output_root).expanduser().resolve() / "mechanism_compact_cache")


def parse_day(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def validate_day(day: date) -> None:
    if not SUPPORTED_START <= day <= SUPPORTED_END:
        raise ValueError(
            f"{day.isoformat()} is outside the requested "
            f"{SUPPORTED_START.isoformat()} to {SUPPORTED_END.isoformat()} interval"
        )


def iter_days(start: str | date, end: str | date) -> Iterator[date]:
    current = parse_day(start)
    final = parse_day(end)
    validate_day(current)
    validate_day(final)
    if current > final:
        raise ValueError("start date must not be after end date")
    while current <= final:
        yield current
        current += timedelta(days=1)


def stream_number(day: date) -> int:
    """Return the MERRA-2 production stream for the requested granule.

    The 2017-2019 archive belongs to stream 400.  The checked 2020-2023
    manifest is retained because NASA re-issued a small number of those days
    under stream 401.  A separately checked 2024-2025 CMR manifest supports
    later clean test years.
    """
    validate_day(day)
    if day < date(2020, 1, 1):
        return 400
    if day <= STREAM_MANIFEST_2023_END:
        mapping = _stream_manifest()["stream_by_date"]
    else:
        mapping = _extended_stream_manifest()["stream_by_date"]
    try:
        return int(mapping[day.isoformat()])
    except KeyError as error:
        raise FileNotFoundError(
            f"stream manifest has no entry for {day.isoformat()}"
        ) from error


@lru_cache(maxsize=1)
def _stream_manifest() -> dict:
    path = Path(__file__).with_name("merra2_streams_2020_2023.json")
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; run build_merra2_stream_manifest.py first"
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("date_count") != 1461:
        raise ValueError("MERRA-2 stream manifest must contain 1461 dates")
    return manifest


@lru_cache(maxsize=1)
def _extended_stream_manifest() -> dict:
    path = Path(__file__).with_name("merra2_streams_2024_2025.json")
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; run build_merra2_stream_manifest.py "
            "--start 2024-01-01 --end 2025-12-31 first"
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("date_count") != 731:
        raise ValueError("2024-2025 MERRA-2 stream manifest must contain 731 dates")
    return manifest


def granule_filename(product: Product, day: str | date) -> str:
    parsed = parse_day(day)
    validate_day(parsed)
    return (
        f"MERRA2_{stream_number(parsed)}.{product.file_tag}."
        f"{parsed:%Y%m%d}.nc4"
    )


def granule_url(product: Product | str, day: str | date) -> str:
    selected = PRODUCTS[product] if isinstance(product, str) else product
    parsed = parse_day(day)
    filename = granule_filename(selected, parsed)
    return (
        f"{MERRA2_BASE_URL}/{selected.collection}.{MERRA2_VERSION}/"
        f"{parsed:%Y}/{parsed:%m}/{filename}"
    )


def build_link_manifest(start: str | date, end: str | date) -> list[dict[str, str]]:
    return [
        {
            "date": day.isoformat(),
            "product": product.key,
            "url": granule_url(product, day),
        }
        for day in iter_days(start, end)
        for product in PRODUCTS.values()
    ]


def _validate_bbox(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    if len(bbox) != 4:
        raise ValueError("bbox must contain west south east north")
    west, south, east, north = (float(value) for value in bbox)
    if west >= east or south >= north:
        raise ValueError("bbox requires west < east and south < north")
    if not (-180 <= west <= 180 and -180 <= east <= 180):
        raise ValueError("bbox longitudes must be in [-180, 180]")
    if not (-90 <= south <= 90 and -90 <= north <= 90):
        raise ValueError("bbox latitudes must be in [-90, 90]")
    return west, south, east, north


def _select_three_hourly(ds: xr.Dataset) -> xr.Dataset:
    if "time" not in ds.coords:
        raise KeyError("MERRA-2 dataset has no time coordinate")
    hours = ds.time.dt.hour
    minutes = ds.time.dt.minute
    mask = hours.isin(THREE_HOURLY_HOURS) & (minutes == 30)
    selected = ds.sel(time=mask)
    if selected.sizes.get("time", 0) != 8:
        found = [str(value) for value in selected.time.values]
        raise ValueError(f"expected 8 three-hourly records, found {found}")
    return selected


def _select_model_levels(ds: xr.Dataset, levels: Sequence[int]) -> xr.Dataset:
    if "lev" not in ds.dims:
        raise KeyError("upper-air MERRA-2 dataset has no lev dimension")
    coordinate = np.asarray(ds["lev"].values)
    wanted = np.asarray(levels)
    if np.all(np.isin(wanted, coordinate)):
        return ds.sel(lev=wanted)
    if coordinate.size == 72:
        return ds.isel(lev=[level - 1 for level in levels]).assign_coords(
            lev=("lev", wanted)
        )
    raise ValueError(
        f"cannot map requested model levels {list(levels)} from {coordinate.tolist()}"
    )


def subset_dataset(
    ds: xr.Dataset,
    product: Product,
    bbox: Sequence[float] = EAST_ASIA_BBOX,
) -> xr.Dataset:
    west, south, east, north = _validate_bbox(bbox)
    missing = [name for name in product.variables if name not in ds.data_vars]
    if missing:
        raise KeyError(f"{product.collection} is missing variables: {missing}")
    selected = ds[list(product.variables)]
    selected = selected.sel(lon=slice(west, east), lat=slice(south, north))
    selected = _select_three_hourly(selected)
    if product.levels:
        selected = _select_model_levels(selected, product.levels)
    if selected.sizes.get("lat", 0) == 0 or selected.sizes.get("lon", 0) == 0:
        raise ValueError("bbox produced an empty spatial selection")
    return selected


def dataset_to_training_array(ds: xr.Dataset) -> xr.DataArray:
    """Return paper-compatible data as [time, channel, lat, lon]."""
    two_d_names = [
        name for name in (*AEROSOL_VARIABLES, *SURFACE_VARIABLES) if name in ds
    ]
    upper_names = [name for name in UPPER_AIR_VARIABLES if name in ds]
    if len(two_d_names) != 18 or len(upper_names) != 4:
        raise ValueError("merged day must contain all 54 paper channels")

    two_d = ds[two_d_names].to_array("channel").transpose(
        "time", "channel", "lat", "lon"
    )
    upper = ds[upper_names].to_array("upper_variable").transpose(
        "time", "upper_variable", "lev", "lat", "lon"
    )
    upper = upper.stack(channel=("upper_variable", "lev")).transpose(
        "time", "channel", "lat", "lon"
    )
    upper_labels = [
        f"{variable}@L{int(level)}"
        for variable, level in upper.indexes["channel"].tolist()
    ]
    upper = upper.reset_index("channel", drop=True).assign_coords(
        channel=upper_labels
    )
    result = xr.concat([two_d, upper], dim="channel")
    if result.sizes["channel"] != 54:
        raise AssertionError(f"expected 54 channels, got {result.sizes['channel']}")
    return result.astype(np.float32)


class MERRA2OnDemand:
    """Fail-fast, one-day-at-a-time MERRA-2 training data provider."""

    def __init__(
        self,
        cache_root: str | os.PathLike[str],
        bbox: Sequence[float] = EAST_ASIA_BBOX,
    ) -> None:
        self.cache_root = Path(cache_root).expanduser().resolve()
        self.bbox = _validate_bbox(bbox)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._filesystem = None
        self._earthaccess = None
        self._opendap_session = None
        self._granule_urls: dict[tuple[str, date], str] = {}
        self._granules: dict[tuple[str, date], object] = {}

    def authenticate(self, strategy: str = "netrc", persist: bool = False) -> None:
        import earthaccess
        from requests.exceptions import ConnectionError as RequestsConnectionError
        from requests.exceptions import Timeout as RequestsTimeout

        max_attempts = int(
            os.environ.get("EARTHDATA_AUTH_MAX_ATTEMPTS", "100")
        )
        if max_attempts < 1:
            raise ValueError("EARTHDATA_AUTH_MAX_ATTEMPTS must be >= 1")

        for attempt in range(1, max_attempts + 1):
            try:
                earthaccess.login(strategy=strategy, persist=persist)
                filesystem = earthaccess.get_fsspec_https_session()
                token_info = earthaccess.get_edl_token()
                break
            except (RequestsConnectionError, RequestsTimeout) as error:
                if attempt == max_attempts:
                    raise
                delay = min(2 ** attempt, 30)
                print(
                    "Transient Earthdata authentication error "
                    f"({attempt}/{max_attempts}); retrying in {delay}s: "
                    f"{type(error).__name__}",
                    flush=True,
                )
                time.sleep(delay)
        else:
            raise AssertionError("unreachable authentication retry loop")

        token = (
            token_info.get("access_token")
            if isinstance(token_info, dict)
            else token_info
        )
        if not token:
            raise RuntimeError("Earthdata login did not return an access token")
        from pydap.net import create_session

        self._earthaccess = earthaccess
        self._filesystem = filesystem
        self._opendap_session = create_session(
            session_kwargs={
                "token": token,
                "retry_args": {
                    "total": 2,
                    "status": 1,
                    "connect": 1,
                    "backoff_factor": 0.2,
                    "status_forcelist": [500, 502, 503, 504],
                    "allowed_methods": ["GET"],
                },
            }
        )

    def resolve_granule(
        self,
        product: Product | str,
        day: str | date,
    ) -> object:
        """Discover one exact Earthdata Cloud granule object through CMR.

        CMR is authoritative for the current object location.  Requiring the
        cloud origin prevents an accidental fallback to GES DISC's retired
        ``*.eosdis.nasa.gov`` on-premises hosts.
        """
        selected = PRODUCTS[product] if isinstance(product, str) else product
        parsed = parse_day(day)
        validate_day(parsed)
        key = (selected.key, parsed)
        if key in self._granules:
            return self._granules[key]
        if self._earthaccess is None:
            raise RuntimeError("call authenticate() before CMR discovery")

        start = f"{parsed.isoformat()}T00:00:00Z"
        end = f"{parsed.isoformat()}T23:59:59Z"
        results = self._earthaccess.search_data(
            short_name=selected.collection,
            version=MERRA2_VERSION,
            temporal=(start, end),
            cloud_hosted=True,
            count=10,
        )
        expected = granule_filename(selected, parsed)
        matches = [
            (result, link)
            for result in results
            for link in result.data_links()
            if link.startswith(MERRA2_CLOUD_ORIGIN)
            and link.rsplit("/", 1)[-1] == expected
        ]
        unique_matches = {link: result for result, link in matches}
        if len(unique_matches) != 1:
            raise FileNotFoundError(
                f"CMR returned {len(unique_matches)} cloud matches for "
                f"{selected.collection} {parsed.isoformat()} ({expected})"
            )
        url, granule = unique_matches.popitem()
        self._granules[key] = granule
        self._granule_urls[key] = url
        return granule

    def resolve_granule_url(
        self,
        product: Product | str,
        day: str | date,
    ) -> str:
        selected = PRODUCTS[product] if isinstance(product, str) else product
        parsed = parse_day(day)
        key = (selected.key, parsed)
        self.resolve_granule(selected, parsed)
        return self._granule_urls[key]

    def open_granule(
        self,
        product: Product | str,
        day: str | date,
    ):
        """Open through earthaccess so provider-specific auth is preserved."""
        if self._earthaccess is None:
            raise RuntimeError("call authenticate() before remote access")
        granule = self.resolve_granule(product, day)
        return self._earthaccess.open(
            [granule],
            show_progress=False,
            open_kwargs={"cache_type": "blockcache"},
        )[0]

    def resolve_opendap_request(
        self,
        product: Product | str,
        day: str | date,
        variables: Sequence[str] | None = None,
        time_range: tuple[int, int] | None = None,
    ) -> tuple[str, dict[str, str]]:
        """Build an authenticated DAP4 NetCDF subset request from CMR metadata."""
        selected = PRODUCTS[product] if isinstance(product, str) else product
        parsed = parse_day(day)
        validate_day(parsed)
        opendap_url = (
            "https://opendap.earthdata.nasa.gov/collections/"
            f"{selected.concept_id}/granules/{selected.collection}.{MERRA2_VERSION}"
            f"%3A{granule_filename(selected, parsed)}"
        )
        west, south, east, north = self.bbox
        lon_first = max(0, int(np.ceil((west + 180.0) / 0.625 - 1.0e-8)))
        lon_last = min(575, int(np.floor((east + 180.0) / 0.625 + 1.0e-8)))
        lat_first = max(0, int(np.ceil((south + 90.0) / 0.5 - 1.0e-8)))
        lat_last = min(360, int(np.floor((north + 90.0) / 0.5 + 1.0e-8)))
        lon_slice = f"[{lon_first}:1:{lon_last}]"
        lat_slice = f"[{lat_first}:1:{lat_last}]"
        if selected.levels:
            time_first, time_last = time_range or (0, 7)
            if not (0 <= time_first <= time_last <= 7):
                raise ValueError("upper-air time_range must be within [0, 7]")
            time_slice = f"[{time_first}:1:{time_last}]"
            level_slice = f"[{min(selected.levels) - 1}:1:{max(selected.levels) - 1}]"
            data_slice = time_slice + level_slice + lat_slice + lon_slice
        else:
            if time_range is not None:
                raise ValueError("time_range is only supported for upper-air products")
            time_slice = "[1:3:22]"
            level_slice = ""
            data_slice = time_slice + lat_slice + lon_slice

        requested = tuple(variables) if variables is not None else selected.variables
        unknown = sorted(set(requested).difference(selected.variables))
        if unknown:
            raise ValueError(f"variables are not in {selected.collection}: {unknown}")
        expressions = [f"/{name}{data_slice}" for name in requested]
        expressions.extend(
            [
                f"/time{time_slice}",
                f"/lat{lat_slice}",
                f"/lon{lon_slice}",
            ]
        )
        if selected.levels:
            expressions.append(f"/lev{level_slice}")
        return opendap_url + ".dap.nc4", {"dap4.ce": ";".join(expressions)}

    def _download_opendap_subset(
        self,
        product: Product | str,
        day: str | date,
        variables: Sequence[str] | None = None,
        time_range: tuple[int, int] | None = None,
    ) -> tuple[bytes, str]:
        if self._opendap_session is None:
            raise RuntimeError("call authenticate() before Cloud OPeNDAP access")
        url, params = self.resolve_opendap_request(
            product, day, variables, time_range=time_range
        )
        # Cloud OPeNDAP occasionally drops otherwise valid long-running
        # requests for several hours.  Keep retrying transient failures so a
        # multi-year streaming run does not die after one bad day.  Operators
        # can still lower the limit explicitly, while non-transient HTTP
        # failures (for example 401/403/404) remain fail-fast below.
        max_attempts = int(
            os.environ.get("MERRA2_OPENDAP_MAX_ATTEMPTS", "100")
        )
        if max_attempts < 1:
            raise ValueError("MERRA2_OPENDAP_MAX_ATTEMPTS must be >= 1")
        read_timeout = float(
            os.environ.get("MERRA2_OPENDAP_READ_TIMEOUT_SECONDS", "180")
        )
        if read_timeout <= 0:
            raise ValueError(
                "MERRA2_OPENDAP_READ_TIMEOUT_SECONDS must be positive"
            )
        selected = PRODUCTS[product] if isinstance(product, str) else product
        trace = os.environ.get("MERRA2_TRACE", "1") != "0"
        for attempt in range(1, max_attempts + 1):
            attempt_started = time.perf_counter()
            if trace:
                print(
                    json.dumps(
                        {
                            "phase": "opendap_start",
                            "product": selected.key,
                            "day": str(parse_day(day)),
                            "variables": list(variables) if variables is not None else list(selected.variables),
                            "time_range": list(time_range) if time_range is not None else None,
                            "attempt": attempt,
                        }
                    ),
                    flush=True,
                )
            try:
                response = self._opendap_session.get(
                    url,
                    params=params,
                    headers={"Accept-Encoding": "identity"},
                    timeout=(60, read_timeout),
                )
                response.raise_for_status()
                payload = response.content
                if trace:
                    print(
                        json.dumps(
                            {
                                "phase": "opendap_done",
                                "product": selected.key,
                                "day": str(parse_day(day)),
                                "variables": list(variables) if variables is not None else list(selected.variables),
                                "time_range": list(time_range) if time_range is not None else None,
                                "attempt": attempt,
                                "bytes": len(payload),
                                "seconds": round(time.perf_counter() - attempt_started, 1),
                            }
                        ),
                        flush=True,
                    )
                return payload, response.url
            except Exception as error:
                status = getattr(getattr(error, "response", None), "status_code", None)
                transient = status is None or status == 429 or status >= 500
                if not transient or attempt == max_attempts:
                    raise
                delay = min(2 ** attempt, 30)
                print(
                    f"Transient Cloud OPeNDAP error for {parse_day(day)} "
                    f"({attempt}/{max_attempts}); retrying in {delay}s: "
                    f"{type(error).__name__}",
                    flush=True,
                )
                time.sleep(delay)
        raise AssertionError("unreachable retry loop")

    def _load_product_subset(
        self,
        product: Product,
        day: date,
    ) -> tuple[xr.Dataset, list[str]]:
        groups = (
            [(name,) for name in product.variables]
            if product.levels
            else [product.variables]
        )
        def load_group(
            variables: tuple[str, ...],
        ) -> tuple[xr.Dataset, list[str]]:
            time_ranges: tuple[tuple[int, int] | None, ...] = (
                ((0, 1), (2, 3), (4, 5), (6, 7))
                if product.levels and tuple(variables) in (("U",), ("V",))
                else (None,)
            )
            partial_product = Product(
                product.key,
                product.collection,
                product.concept_id,
                product.file_tag,
                tuple(variables),
                product.levels,
            )
            time_chunks: list[xr.Dataset] = []
            group_urls: list[str] = []
            for time_range in time_ranges:
                payload, request_url = self._download_opendap_subset(
                    product,
                    day,
                    variables=variables,
                    time_range=time_range,
                )
                with xr.open_dataset(
                    io.BytesIO(payload),
                    engine="h5netcdf",
                ) as source:
                    time_chunks.append(source.load())
                group_urls.append(request_url)
            combined = (
                xr.concat(time_chunks, dim="time")
                if len(time_chunks) > 1
                else time_chunks[0]
            )
            return (
                subset_dataset(combined, partial_product, self.bbox).load(),
                group_urls,
            )

        upper_air_workers = int(
            os.environ.get("MERRA2_UPPER_AIR_WORKERS", "1")
        )
        if upper_air_workers < 1:
            raise ValueError("MERRA2_UPPER_AIR_WORKERS must be >= 1")
        if product.levels and upper_air_workers > 1:
            with ThreadPoolExecutor(
                max_workers=min(upper_air_workers, len(groups)),
                thread_name_prefix="merra2-upper-air",
            ) as executor:
                loaded_groups = list(executor.map(load_group, groups))
        else:
            loaded_groups = [load_group(variables) for variables in groups]

        subsets = [dataset for dataset, _ in loaded_groups]
        urls = [url for _, group_urls in loaded_groups for url in group_urls]
        return xr.merge(subsets, compat="override", join="exact"), urls

    def cache_path(self, product: Product | str, day: str | date) -> Path:
        selected = PRODUCTS[product] if isinstance(product, str) else product
        parsed = parse_day(day)
        validate_day(parsed)
        return self.cache_root / selected.key / f"{parsed:%Y%m%d}.nc"

    def stream_product_day(
        self,
        product: Product | str,
        day: str | date,
    ) -> xr.Dataset:
        """Read one compact product subset into memory without writing data."""
        selected = PRODUCTS[product] if isinstance(product, str) else product
        parsed = parse_day(day)
        validate_day(parsed)
        if self._filesystem is None:
            raise RuntimeError("call authenticate() before remote access")
        compact, urls = self._load_product_subset(selected, parsed)
        compact.attrs.update(
            source_url=json.dumps(urls), subset_bbox=json.dumps(self.bbox)
        )
        return compact

    def stream_day(self, day: str | date) -> xr.Dataset:
        """Merge all four products in memory; no raw or compact file is saved."""
        product_workers = int(os.environ.get("MERRA2_PRODUCT_WORKERS", "1"))
        if product_workers < 1:
            raise ValueError("MERRA2_PRODUCT_WORKERS must be >= 1")
        selected = tuple(PRODUCTS.values())
        if product_workers == 1:
            subsets = [
                self.stream_product_day(product, day) for product in selected
            ]
        else:
            # The four products are independent authenticated HTTP reads.  Run
            # them concurrently so repeated multi-year experiments spend less
            # wall time waiting for NASA responses.  Results stay in product
            # order, and no raw or compact data is written to disk.
            with ThreadPoolExecutor(
                max_workers=min(product_workers, len(selected)),
                thread_name_prefix="merra2-product",
            ) as executor:
                subsets = list(
                    executor.map(
                        lambda product: self.stream_product_day(product, day),
                        selected,
                    )
                )
        return xr.merge(subsets, compat="override", join="exact")

    def stream_training_day(self, day: str | date) -> xr.DataArray:
        return dataset_to_training_array(self.stream_day(day))

    def prepare_product_day(
        self,
        product: Product | str,
        day: str | date,
        overwrite: bool = False,
    ) -> Path:
        selected = PRODUCTS[product] if isinstance(product, str) else product
        parsed = parse_day(day)
        validate_day(parsed)
        target = self.cache_path(selected, parsed)
        if target.exists() and not overwrite:
            return target
        if self._filesystem is None:
            raise RuntimeError("call authenticate() before remote access")

        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".partial")
        compact, urls = self._load_product_subset(selected, parsed)
        url = json.dumps(urls)
        compact.attrs.update(
            source_url=url,
            subset_bbox=json.dumps(self.bbox),
            cache_created_utc=datetime.utcnow().isoformat(timespec="seconds") + "Z",
        )
        encoding = {
            name: {"compression": "gzip", "compression_opts": 4, "shuffle": True}
            for name in compact.data_vars
        }
        compact.to_netcdf(partial, engine="h5netcdf", encoding=encoding)
        os.replace(partial, target)
        self._append_manifest(parsed, selected, url, target)
        return target

    def _append_manifest(
        self, day: date, product: Product, url: str, target: Path
    ) -> None:
        record = {
            "date": day.isoformat(),
            "product": product.key,
            "url": url,
            "path": str(target),
            "bytes": target.stat().st_size,
            "bbox": self.bbox,
        }
        with (self.cache_root / "manifest.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def prepare_day(self, day: str | date, overwrite: bool = False) -> list[Path]:
        return [
            self.prepare_product_day(product, day, overwrite=overwrite)
            for product in PRODUCTS.values()
        ]

    def load_day(self, day: str | date, prepare: bool = True) -> xr.Dataset:
        paths = self.prepare_day(day) if prepare else [
            self.cache_path(product, day) for product in PRODUCTS.values()
        ]
        missing = [path for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"missing cached products: {missing}")
        opened = [xr.open_dataset(path, engine="h5netcdf") for path in paths]
        try:
            return xr.merge(opened, compat="override", join="exact").load()
        finally:
            for dataset in opened:
                dataset.close()

    def training_day(self, day: str | date, prepare: bool = True) -> xr.DataArray:
        return dataset_to_training_array(self.load_day(day, prepare=prepare))

    def iter_training_pairs(
        self,
        start: str | date,
        end: str | date,
        memory_only: bool = False,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.datetime64]]:
        """Yield consecutive 3-hour (input, target, target_time) samples."""
        previous: xr.DataArray | None = None
        for day in iter_days(start, end):
            current = (
                self.stream_training_day(day)
                if memory_only
                else self.training_day(day)
            )
            combined = current if previous is None else xr.concat(
                [previous.isel(time=[-1]), current], dim="time"
            )
            for index in range(combined.sizes["time"] - 1):
                delta = combined.time.values[index + 1] - combined.time.values[index]
                if delta != np.timedelta64(3, "h"):
                    raise ValueError(f"non-3-hour gap encountered: {delta}")
                yield (
                    combined.isel(time=index).values,
                    combined.isel(time=index + 1).values,
                    combined.time.values[index + 1],
                )
            previous = current


def _add_common_range(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--start", default="2017-01-01")
    parser.add_argument("--end", default="2023-12-31")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    links = subparsers.add_parser("links", help="print deterministic official URLs")
    _add_common_range(links)
    links.add_argument("--output", type=Path)

    login = subparsers.add_parser("login", help="interactive Earthdata login")
    login.add_argument(
        "--persist",
        action="store_true",
        help="save plaintext credentials to the standard _netrc file",
    )

    cache = subparsers.add_parser("cache", help="prepare compact daily caches")
    _add_common_range(cache)
    cache.add_argument("--cache-root", type=Path, required=True)
    cache.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        default=EAST_ASIA_BBOX,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
    )
    cache.add_argument(
        "--interactive-login",
        action="store_true",
        help="prompt for Earthdata credentials instead of using _netrc/environment",
    )

    inspect = subparsers.add_parser("inspect", help="show one training-day tensor")
    inspect.add_argument("--date", default="2020-01-01")
    inspect.add_argument("--cache-root", type=Path, required=True)
    inspect.add_argument("--prepare", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "links":
        records = build_link_manifest(args.start, args.end)
        text = "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
            print(f"wrote {len(records)} URLs to {args.output}")
        else:
            print(text)
        return 0

    if args.command == "login":
        provider = MERRA2OnDemand(Path.cwd() / ".merra2-auth-check")
        provider.authenticate(strategy="interactive", persist=args.persist)
        print("Earthdata authentication succeeded")
        return 0

    if args.command == "cache":
        provider = MERRA2OnDemand(args.cache_root, bbox=args.bbox)
        strategy = "interactive" if args.interactive_login else "netrc"
        provider.authenticate(strategy=strategy)
        for day in iter_days(args.start, args.end):
            paths = provider.prepare_day(day)
            print(day.isoformat(), *(str(path) for path in paths))
        return 0

    provider = MERRA2OnDemand(args.cache_root)
    if args.prepare:
        provider.authenticate(strategy="netrc")
    array = provider.training_day(args.date, prepare=args.prepare)
    print(array)
    print("shape:", array.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

