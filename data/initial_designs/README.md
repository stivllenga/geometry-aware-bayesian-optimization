# Shared initial designs

The 60 saved designs are used identically by all four representations. Six initial sizes (`0020`, `0100`, `0300`, `0500`, `0800`, `1000`) each contain ten `design_000.npz`–`design_009.npz` files. The arrays hold zero-based `indices` into the final 9,969-molecule pool; the optional `ids` and `y` provide alignment checks. The Bayesian optimization runner reads these files directly and does not need legacy learning-curve `status.json` files.

Saved target values are float32 and may differ from the higher-precision benchmark CSV by approximately 1e-7; the validator allows up to 1e-6 for this numeric rounding only.
