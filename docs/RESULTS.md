# Results summary

The primary endpoint is three-hour multichannel NRMSE. Values below are means
over five seeds; standard deviations and complete comparison tables are in
`results/`.

| Method | 2022 | 2024 | 2025 |
|---|---:|---:|---:|
| A1 top-k (final) | 0.067309 | 0.067927 | 0.066973 |
| Standard FNO | 0.076317 | 0.076968 | 0.075989 |
| Matched full-gate FNO | 0.073231 | 0.074143 | 0.073107 |
| Attention U-Net | 0.072620 | 0.073148 | 0.072203 |

In 2025 the paired differences from A1 are +0.009016 versus standard FNO,
+0.006134 versus the matched full-gate FNO and +0.005229 versus Attention
U-Net. The corresponding Holm-adjusted p-values are 0.00055, 0.00079 and
0.00079. The same three architectural comparisons survive Holm correction in
2024.

A1 expected and A1 top-k are not statistically distinguishable (2025 difference
−0.000004; Holm p=0.724). Removing the context prior increases 2025 NRMSE by
+0.001449 (Holm p=0.0312), supporting the learned context prior beyond the
context lift.

The evidence is deliberately bounded:

- The full spectral-energy posterior is not the selected method; its 2024/2025
  Holm p-values are 0.121/0.146.
- Soft-trained top-k and STE do not show robust external gains.
- The 2022 twelve-seed STE–A1 difference is small (+0.000166, Holm p=0.0428,
  d_z=0.77) and is not replicated significantly in 2024/2025.
- Rollout favors A1 at 3/6 h; standard FNO is better at 24 h in the 2022
  twelve-seed analysis. The 2024 five-seed 24-h difference is not significant.
- Dust-specific results are heterogeneous: A1 improves over standard FNO and
  Attention U-Net in aggregate, but STE has the lowest 2025 DUEXTTAU error and
  full SC-SIB the lowest DUSMASS error.

The gate diagnostics confirm expected-budget calibration, non-collapsed gate
entropy and context-dependent batch-to-batch variation. Because A1 uses q = p,
its KL is identically zero and prior–posterior mask agreement is mechanical.
