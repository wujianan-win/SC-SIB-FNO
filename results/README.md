# Reported result tables

These CSV files are the compact, publication-facing outputs retained in the
repository. They were compiled from `results/source_json` and do not require
MERRA-2 data or model checkpoints.

- `Table01_model_variants.csv`: context, gate-training and deployment rules.
- `Table02_protocol.csv`: chronology, seeds, rollout and statistical settings.
- `Table03_main_nrmse.csv`: three-hour NRMSE on 2022, 2024 and 2025.
- `Table04_paired_differences.csv`: paired differences and Holm-adjusted p-values.
- `Table05_rollout.csv`: 3/6/12/24-hour rollout NRMSE for A1 and standard FNO.
- `Table06_dust_rmse.csv`: 2025 DUEXTTAU and DUSMASS latitude-weighted RMSE.
- `Table07_gate_diagnostics.csv`: 12-seed 2022 gate diagnostics.
- `Table08_inference_sensitivity.csv`: inference-time budget and temperature sensitivity.
- `Supplement_Table_causal12.csv`: 2022 twelve-seed training-rule contrasts.

The primary uncertainty intervals are paired Student-t intervals across seeds.
Holm correction is applied within each comparison family. The external 2024
and 2025 families contain eight non-final controls; the 2022 rollout family
contains twenty comparisons. The paper reports the complete protocol.
