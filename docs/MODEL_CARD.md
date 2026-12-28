# Model card: SC-SIB-FNO

## Summary

SC-SIB-FNO is a residual Fourier neural operator with a learned
context-conditioned prior over spectral modes. The selected operational
configuration, A1, samples Bernoulli gates during training under an exact
expected budget and deploys a deterministic top-k mask. The full SC-SIB variant
adds a spectral-energy posterior and is retained as a comparator, not as the
reported final model.

## Architecture

- Residual regional Fourier operator.
- Six context-gated Fourier blocks.
- Width 64; 18 × 24 candidate modes per block.
- Context rank 8.
- Two normalized coordinate channels and an eight-dimensional context
  representation in the lift.
- 864 candidate modes per block at the dominant configuration.
- Budget ratio 0.30; gate temperature 0.20.
- Approximately 45.7 million parameters for the A1 variants and the matched
  full-gate FNO reference.

The context contains four calendar features and four coarse dust summaries:
the spatial mean and standard deviation of DUEXTTAU and DUSMASS. All context
features are available at initialization.

## Training

- Training period: 2017–2021.
- One-step target: the state three hours after the input.
- 7,304 AdamW steps, batch size one, learning rate 2 × 10⁻⁴, weight decay 10⁻⁵.
- Objective: grid MSE + 0.05 relative spectral-amplitude loss + 10⁻³ KL term.
- For A1, the posterior equals the context prior, so the KL term is identically
  zero.
- Main evaluation uses five seeds, 20261123–20261127.
- The 2022 causal analysis uses ten seeds and a conditional extension to twelve.

## Comparison models

- Standard FNO with the context lift.
- Matched full-gate FNO: same spectral backbone, all gates open, no context lift.
- Attention U-Net: convolutional attention baseline.
- Persistence.
- A1 expected, STE top-k, soft-trained top-k, no-context A1, and full SC-SIB.

## Scope and limitations

The evaluation covers one region, one held-out year, and five seeds for the
main tests. The 24-hour rollout is not uniformly favorable to A1. The gate
probabilities are not calibrated predictive uncertainties, and the deployed
model is deterministic. The repository supports the bounded operator-level
claim in the manuscript, not an operational weather or dust forecasting claim.
