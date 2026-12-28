# SC-SIB-FNO

Stochastic Context-Conditioned Spectral Information Bottleneck for Budgeted
Neural Operators.

This repository contains the research code, data access layer, compact result
tables, documentation and checkpoint manifest for the SC-SIB-FNO study. The
final method is the lean **A1 top-k** configuration: a learned
context-conditioned spectral prior, exact-budget Bernoulli training, and
deterministic top-k deployment. The full spectral-energy posterior variant is
retained as a comparator.

## Scope

- Region: East Asia, 70-150 E and 15-60 N.
- Data: NASA MERRA-2, 54 channels, 91 x 129 grid, three-hourly.
- Training: 2017-2021; validation: 2022; excluded: 2023.
- Evaluation: 2024 retrospective and 2025 held-out test.
- Main seeds: 20261123-20261127 (five seeds).
- Model: six context-gated Fourier blocks; width 64; 18 x 24 modes; context
  rank 8; budget ratio 0.30; gate temperature 0.20; about 45.7M parameters.
- Selected method: A1 top-k. Full SC-SIB, STE, soft training, expected-gate
  deployment, no-context gating, standard FNO, matched full-gate FNO and
  Attention U-Net are compared.

This is a bounded regional operator study, not an operational weather or dust
forecasting system.

## Repository layout

```text
scsibfno/                   research code, model, data stream, training/evaluation
data/README.md              data access and local cache policy
docs/                       data contract, model card, reproducibility, results
examples/                   data-free synthetic forward-pass smoke test
results/                    publication-facing CSV tables and source summaries
tests/                      CPU-only unit tests
weights/                    LFS pointers and checkpoint manifest
run_experiment.py           command-line entry point
MERRA2_Preprocessing_Guide.md
requirements.txt            direct dependencies
requirements-lock.txt       complete environment lock
pyproject.toml              package metadata
```

Large model outputs, raw MERRA-2 caches, optimizer workspaces and evaluation
arrays are intentionally excluded from the repository tree.

## Installation

Python 3.10 or newer is required.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For the test extra:

```powershell
python -m pip install -e ".[dev]"
```

For a fully pinned environment:

```powershell
python -m pip install -r requirements-lock.txt
```

## Data access

MERRA-2 is accessed through Earthdata Cloud OPeNDAP. Credentials are never
stored in the repository. Authenticate once and run a single-day preflight:

```powershell
python -m scsibfno.merra2_stream login
python run_experiment.py preflight --date 2022-01-01
```

The stream reader uses the committed manifests for the 2020-2023 and 2024-2025
source streams. See [MERRA2_Preprocessing_Guide.md](MERRA2_Preprocessing_Guide.md)
and [docs/DATA.md](docs/DATA.md) for products, variables, levels, channel order
and chronological splits. Raw granules and local caches are not redistributed.

## Data-free quickstart

Verify installation and the forward pass without downloading data:

```powershell
python examples/synthetic_quickstart.py
```

The example runs a small 54-channel SC-SIB-FNO with a synthetic context and
prints output shape, expected retention, mean gate entropy, KL and parameter
count.

## Training

The selected A1 top-k model uses the exact-budget stochastic configuration:

```powershell
python run_experiment.py train ^
  --output-root outputs/final ^
  --variants scsib_std_static_prior_topk ^
  --seed 20261123
```

Repeat with seeds 20261124-20261127. The command uses the common data stream,
7,304 optimization steps, batch size one, AdamW at 2e-4, weight decay 1e-5,
and the objective described in the documentation. The matched full-gate
reference uses `--variants fno`; the independent standard FNO uses
`--variants fno_standard`. Variant definitions are in
`scsibfno/train_merra2_mechanism.py`.

The 2022 causal analysis extends the ten-seed comparison conditionally to
twelve seeds. The 2024 and 2025 periods are evaluation-only and are not used for
configuration selection.

## Evaluation

The evaluation and rollout modules expose their own options:

```powershell
python run_experiment.py evaluate --help
python run_experiment.py rollout --help
python run_experiment.py diagnose-gates --help
python run_experiment.py summarize --help
```

A typical held-out evaluation uses the corresponding summary year, for example:

```powershell
python run_experiment.py evaluate ^
  --output-root outputs/final ^
  --variants scsib_std_static_prior_topk ^
  --seed 20261123 ^
  --validation-start 2025-01-01 ^
  --validation-end 2025-12-31 ^
  --evaluation-role final_test
```

## Reported evidence

On the 2025 held-out test, A1 top-k reaches three-hour NRMSE
0.066973 +/- 0.000760, compared with 0.075989 +/- 0.000539 for standard FNO,
0.073107 +/- 0.000846 for the matched full-gate FNO and 0.072203 +/- 0.000564
for Attention U-Net. The three architectural differences survive Holm
correction. The same ordering is present in the 2024 retrospective evaluation
and the 2022 validation.

A1 expected and A1 top-k are statistically indistinguishable in 2025 (difference
-0.000004; Holm p=0.724). Removing the context prior increases 2025 NRMSE to
0.068422 (Holm p=0.0312). The full spectral-energy posterior, soft training and
STE do not show robust external gains; the small 2022 twelve-seed STE effect is
not replicated significantly in 2024 or 2025. Rollout favors A1 at 3/6 h but
standard FNO at 24 h in the 2022 twelve-seed analysis. These limitations are part
of the stated scope.

The eight publication tables are exported to `results/`, with the source JSON
summaries in `results/source_json/` and a compact summary in
[docs/RESULTS.md](docs/RESULTS.md).

## Checkpoints

The final A1 top-k checkpoint identities are represented by LFS pointers under
`weights/checkpoints/`, with SHA-256 digests in
`weights/checkpoint_manifest.csv`. Binary weights are archived separately
because the full multi-seed project exceeds the practical size of a source
repository. See [weights/README.md](weights/README.md).

## Tests

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

The suite currently contains 31 CPU-only tests covering model shapes, exact
budget calibration, rollouts, validation, gate behavior and mocked
data-stream pathways. It does not require MERRA-2 downloads.

## Limitations

- One region, one held-out year and five seeds for the main tests.
- 2024 is a retrospective extension, not a second independent year.
- No 2025 rollout or second-region experiment.
- Attention U-Net is a convolutional attention baseline, not a modern weather
  foundation model.
- Gate probabilities are not calibrated predictive uncertainties.
- The spectral-energy posterior and stochastic-training effects are not robust
  external gains.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and
[docs/MODEL_CARD.md](docs/MODEL_CARD.md) before reusing the results.

Corresponding author: Jun Guo (`junguo0407@cuit.edu.cn`).

## Citation

If this repository is used, cite the SC-SIB-FNO manuscript and the exact
repository commit.

```bibtex
@misc{scsibfno2026,
  title  = {SC-SIB-FNO: Stochastic Context-Conditioned Spectral Information Bottleneck for Budgeted Neural Operators},
  author = {Wu, Jianan and Guo, Jun and Gou, Zhongyu and Fan, Xin},
  year   = {2026},
  note   = {Research code and reproducibility repository}
}
```

## License

The source code and documentation are provided under the Apache License 2.0 in
`LICENSE`, following the template of the supplied DIB-FNO repository. Data and
third-party materials remain subject to their respective terms.
