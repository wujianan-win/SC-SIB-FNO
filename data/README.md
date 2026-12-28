# Data

The MERRA-2 source data are not redistributed in this repository. The
on-demand reader in `scsibfno/merra2_stream.py` discovers the official NASA
granules and writes compact daily caches containing only the East Asia window
and the requested variables. The authenticated stream requires an Earthdata
account; credentials are supplied through the runtime authentication flow, not
stored in the repository.

See `docs/DATA.md` for the 54-channel data contract, domain, variables and
chronological splits. The two `merra2_streams_*.json` files beside the reader
provide deterministic stream manifests. A typical local layout is:

```text
data/
  cache/                 # generated daily compact caches (ignored)
  canonical/             # optional derived datasets (ignored)
  README.md
```
