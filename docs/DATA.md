# Data contract

## Source

The experiments use NASA MERRA-2 reanalysis, version 5.12.4, accessed through
Earthdata Cloud OPeNDAP. The local workflow requests only the East Asia window,
the selected variables, pressure levels, and time range. Raw global granules
are not mirror-synchronized.

| Product | Short name | Earthdata collection |
|---|---|---|
| Aerosol diagnostics | M2T1NXAER | C1276812830-GES_DISC |
| Surface fluxes | M2T1NXFLX | C1276812838-GES_DISC |
| Single-level meteorology | M2T1NXSLV | C1276812863-GES_DISC |
| Assimilated 3D meteorology | M2T3NVASM | C1276812925-GES_DISC |

The request uses the standard Earthdata authentication path. The source code
does not contain credentials; authenticate through the runner, `_netrc`, or the
environment supported by `earthaccess`.

## Domain and grid

- Region: East Asia, 70–150° E and 15–60° N.
- Native latitude–longitude grid: 0.625° × 0.5°.
- Model grid: 91 × 129.
- Temporal spacing: 3 hours.
- Daily target times: 01:30, 04:30, 07:30, 10:30, 13:30, 16:30, 19:30 and 22:30.
- Training samples are consecutive 3-hour input–target pairs.

## Channels

54 channels are constructed from:

- Aerosol: `TOTEXTTAU`, `TOTSCATAU`, `SUEXTTAU`, `DUEXTTAU`, `BCEXTTAU`,
  `OCEXTTAU`, `SSEXTTAU`, `SO4SMASS`, `DUSMASS`, `BCSMASS`, `OCSMASS`,
  `SSSMASS`.
- Surface: `QLML`, `TLML`, `ULML`, `VLML`, `SLP`, `PRECTOT`.
- Upper air: `QV`, `T`, `U`, `V` on model levels 72, 68, 63, 60, 56, 53, 51,
  48, 45.

The primary dust diagnostics are `DUEXTTAU` (column dust extinction optical
depth) and `DUSMASS` (near-surface dust mass concentration).

## Chronology

- Training: 2017-01-01 through 2021-12-31.
- Validation and ablation: 2022.
- Excluded from the clean protocol: 2023.
- Retrospective evaluation: 2024.
- Held-out test: 2025.

Model selection uses 2022 only. The 2024 and 2025 periods are not used to retune
the reported configurations. See `merra2_stream.py` for the canonical channel
order and on-demand cache implementation.
