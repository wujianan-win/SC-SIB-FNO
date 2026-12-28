# Reproducibility

## Environment

Install Python 3.10 or newer and the dependencies in `requirements.txt`:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For the full lock file:

```powershell
python -m pip install -r requirements-lock.txt
```

## Data authentication

Authenticate once through the MERRA-2 stream CLI, or use the standard
Earthdata environment/_netrc configuration:

```powershell
python -m scsibfno.merra2_stream login
python run_experiment.py preflight --date 2022-01-01
```

The raw MERRA-2 cache is not part of this repository. The stream reads only the
East Asia window and writes compact daily caches through the `merra2_stream`
CLI.

## Long training protocol

The reported final configuration is:

```powershell
python run_experiment.py train ^
  --output-root outputs/final ^
  --variants scsib_std_static_prior_topk ^
  --seed 20261123
```

Use the seed list 20261123–20261127 for the five-seed main comparison. The
matched full-gate FNO uses `--variants fno`; the independent standard FNO uses
`--variants fno_standard`. Additional gate variants are defined in
`scsibfno/train_merra2_mechanism.py`.

## Evaluation and rollout

```powershell
python run_experiment.py evaluate --help
python run_experiment.py rollout --help
python run_experiment.py diagnose-gates --help
python run_experiment.py summarize --help
```

The reported results were evaluated on 2022 validation, 2024 retrospective and
2025 held-out periods. The year 2023 is excluded. The 2022 causal analysis uses
ten seeds and a pre-planned conditional extension to twelve seeds when the
ten-seed paired interval crosses zero.

## Checkpoint and table policy

Large checkpoints are not committed directly. `weights/README.md` documents
the expected model roles and checkpoint layout. The compact result tables in
`results/` are already included; their source summaries are retained in
`results/source_json/`.

## Tests and quickstart

```powershell
python -m unittest discover -s tests -p "test_*.py"
python examples/synthetic_quickstart.py
```

The automated tests are CPU-only and use synthetic tensors or mocked data
providers. They do not download MERRA-2 data.
