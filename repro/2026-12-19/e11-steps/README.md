# E11: one pinned noiseless 3-XOR path, actual K64 and K128
The six original aggregate plots and their exact table inputs are included. No model checkpoints, physical case rows or raw instrument records are needed to reproduce these plots.

| H (equations) | Original K64 | Extended K128 |
|---:|:---|:---|
| 12 | [PNG](figures/xor-chain-12.png) | [PNG](figures/xor-chain-12-steps-128.png) |
| 24 | [PNG](figures/xor-chain-24.png) | [PNG](figures/xor-chain-24-steps-128.png) |
| 64 | [PNG](figures/xor-chain-64.png) | [PNG](figures/xor-chain-64-steps-128.png) |

- [K64 table](whole-by-step-64.ru.md) and [per-distance counts](propagation-by-distance-64.csv).
- [K128 table](whole-by-step-128.ru.md), [1,152 aggregate whole/far rows](whole-far-steps-128.csv), and [interpretation](K128-notes.ru.md).
- [STRM initialization correction](STRM-initialization-erratum.ru.md).
- [Native K64 driver](../../../experiments/E11/wider_chain_every_update.py), [native K128 driver](../../../experiments/E11/wider_K128_native.py), [K64 grader](../../../experiments/E11/wider_chain_propagation_cold.py), [K128 grader](../../../experiments/E11/wider_K128_cold.py). Native source references require the original weight/trace inputs, not included. Historical private fit identifiers are supplied separately if applicable.

To regenerate the SVG and PNG plots, install Python 3 and librsvg (rsvg-convert); from here:

    mkdir -p plots-rebuilt
    python3 plot_64.py whole-by-step-64.ru.md plots-rebuilt
    python3 plot_128.py whole-by-step-128.ru.md plots-rebuilt

All 1–64 plotted counts coincide between both capture runs. The denominator 192 is 64 physical pairs × three fitted weights, not 192 independent geometries. K counts actual updates, not matched wall time or FLOPs.
