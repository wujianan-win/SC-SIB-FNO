"""Build a MERRA-2 production-stream manifest from NASA CMR.

The original 2020-2023 manifest remains the default.  Pass --start, --end and
--output to build a later-year manifest, e.g. 2024-2025 for the clean test
period.  CMR queries are public; no Earthdata credential is needed to build
the stream map.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Sequence

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


COLLECTIONS = {
    "aer": "C1276812830-GES_DISC",
    "flx": "C1276812838-GES_DISC",
    "slv": "C1276812863-GES_DISC",
    "asm": "C1276812925-GES_DISC",
}
PATTERN = re.compile(r"^MERRA2_(\d+)\..*\.(\d{8})\.nc4$")
DEFAULT_START = date(2020, 1, 1)
DEFAULT_END = date(2023, 12, 31)


def expected_dates(start: date = DEFAULT_START, end: date = DEFAULT_END) -> list[str]:
    result: list[str] = []
    current = start
    while current <= end:
        result.append(current.isoformat())
        current += timedelta(days=1)
    return result


def parser() -> argparse.ArgumentParser:
    item = argparse.ArgumentParser(description=__doc__)
    item.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    item.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END)
    item.add_argument(
        "--output",
        type=Path,
        default=None,
        help="default: merra2_streams_<start>_<end>.json beside this script",
    )
    return item


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.start > args.end:
        raise ValueError("--start must not be after --end")
    session = requests.Session()
    retry = Retry(
        total=8,
        connect=8,
        read=8,
        status=5,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    product_maps: dict[str, dict[str, int]] = {}
    for key, concept_id in COLLECTIONS.items():
        response = session.get(
            "https://cmr.earthdata.nasa.gov/search/granules.json",
            params={
                "collection_concept_id": concept_id,
                "temporal": (
                    f"{args.start.isoformat()}T00:00:00Z,"
                    f"{args.end.isoformat()}T23:59:59Z"
                ),
                "page_size": 2000,
            },
            timeout=180,
        )
        response.raise_for_status()
        mapping: dict[str, int] = {}
        for entry in response.json()["feed"]["entry"]:
            filename = entry["producer_granule_id"]
            match = PATTERN.match(filename)
            if match is None:
                raise ValueError(f"unexpected MERRA-2 filename: {filename}")
            stamp = date.fromisoformat(
                f"{match.group(2)[:4]}-{match.group(2)[4:6]}-{match.group(2)[6:]}"
            ).isoformat()
            mapping[stamp] = int(match.group(1))
        product_maps[key] = mapping
        print(key, concept_id, len(mapping), flush=True)

    expected = expected_dates(args.start, args.end)
    baseline = product_maps["aer"]
    for key, mapping in product_maps.items():
        if sorted(mapping) != expected:
            missing = sorted(set(expected).difference(mapping))
            extra = sorted(set(mapping).difference(expected))
            raise ValueError(f"{key} date mismatch; missing={missing}, extra={extra}")
        if mapping != baseline:
            differences = [day for day in expected if mapping[day] != baseline[day]]
            raise ValueError(f"stream mismatch for {key}: {differences[:20]}")

    output = args.output or Path(__file__).with_name(
        f"merra2_streams_{args.start:%Y}_{args.end:%Y}.json"
    )
    payload = {
        "source": "NASA Common Metadata Repository",
        "collections": COLLECTIONS,
        "start": args.start.isoformat(),
        "end": args.end.isoformat(),
        "date_count": len(expected),
        "stream_by_date": baseline,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output} ({output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
