# MERRA-2 preprocessing guide

The model is trained from an on-demand NASA MERRA-2 stream. Raw global
granules are not downloaded or redistributed.

## 1. Authentication

Authenticate once with Earthdata, or provide the standard `_netrc` or
environment configuration:

```powershell
python -m scsibfno.merra2_stream login
```

The code reads credentials from the Earthdata-supported runtime environment and
never writes them into this repository.

## 2. Source products and variables

The stream uses four MERRA-2 products:

- `M2T1NXAER`: aerosol diagnostics;
- `M2T1NXFLX`: surface fluxes;
- `M2T1NXSLV`: single-level meteorology;
- `M2T3NVASM`: assimilated three-dimensional meteorology.

The 54-channel contract includes aerosol optical depth and mass fields, surface
meteorology, and upper-air `QV`, `T`, `U`, `V` on model levels
72, 68, 63, 60, 56, 53, 51, 48 and 45. The primary dust diagnostics are
`DUEXTTAU` and `DUSMASS`. See `docs/DATA.md` for the complete contract.

## 3. Build compact daily caches

```powershell
python -m scsibfno.merra2_stream cache ^
  --start 2017-01-01 ^
  --end 2021-12-31 ^
  --cache-root data/cache
```

The reader requests only the East Asia window and selected variables. The
cache contains compact NetCDF files and a provenance manifest. The manifest is
not raw model data and is safe to inspect.

## 4. Validate a single day

```powershell
python run_experiment.py preflight --date 2022-01-01
```

The preflight checks authentication, stream discovery, channel ordering,
compact-cache writing and the 3-hour input-target contract without retaining
raw granules.

## 5. Stream manifests

Two deterministic stream manifests are committed beside the reader:

- `scsibfno/merra2_streams_2020_2023.json`
- `scsibfno/merra2_streams_2024_2025.json`

Copies are also retained in `data/manifests/`. The manifests define the
official source URLs for the stream years; they do not contain credentials.

## 6. Storage policy

The local cache, raw granules, generated outputs, optimizer workspaces and
evaluation arrays are excluded from the repository. A complete project run
requires local storage for daily caches and checkpoints; exact storage depends
on the selected interval and cache layout.
