# Checkpoints

The five final A1 top-k checkpoints are represented by Git LFS pointer files in
`checkpoints/`:

- `scsib_std_static_prior_topk_seed_20261123.pt`
- `scsib_std_static_prior_topk_seed_20261124.pt`
- `scsib_std_static_prior_topk_seed_20261125.pt`
- `scsib_std_static_prior_topk_seed_20261126.pt`
- `scsib_std_static_prior_topk_seed_20261127.pt`

Their SHA-256 digests and payload sizes are recorded in
`checkpoint_manifest.csv`. The addressable source paths in that manifest are
repository-relative paths from the original project tree.

The final method is the A1 top-k configuration: six context-gated Fourier
blocks, context prior enabled, exact expected budget 0.30, gate temperature
0.20, and deterministic top-k deployment. The full SC-SIB spectral-energy
posterior and the alternative gate-training models were evaluated as controls;
they are not the selected checkpoint set.

The pointer files document identity and integrity but do not contain weights.
Obtain the corresponding LFS objects from the project model archive or
regenerate the models with the training commands in the README. The standard
FNO, matched full-gate FNO and Attention U-Net checkpoints are likewise
available in the project archive or can be retrained from the same data and
step budget.

See `docs/MODEL_CARD.md` and `docs/REPRODUCIBILITY.md` before reusing these
research artifacts.
