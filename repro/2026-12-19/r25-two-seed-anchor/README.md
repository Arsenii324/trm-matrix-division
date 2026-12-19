# R25: learned recurrence on random XOR and paired clean chains

This is the completed, fixed two-fit **Dot Cloud Linux CPU** anchor, not the Kaggle continuation, tuned hold, or historical E11 trained on chains. Graph STRM, attention-based EBR and pairwise EBR were independently trained from scratch (fit seeds 29/53; n=24; 1,280 × B8 updates) only on small consistent noiseless random ternary GF(2) equations. Graph structure, right-hand sides and the stated known bits were made available. No analytic witness, independent restart or ranking oracle is used to produce answers. Fit widths and operators are graph adaptations, not stock training on the authors' benchmark. A physical inference step is not the same cost for the three methods.

- [Random test, exact witnesses by dimension and known inputs](figures/01-random-whole-by-size-and-pins.png)
- [Paired chains at W81, both whole and far](figures/02-chain-W81-whole-and-far.png)
- [Paired chains at W129, both whole and far](figures/03-chain-W129-whole-and-far.png)
- [Work receipts at the physical cap](native-work.csv.gz), [all captured metrics](metrics.csv.gz), [paired width control](matched-width.csv.gz), [success-to-failure transitions](temporal-pairs.csv.gz)

The six random n×m cells and eleven physical chain renders use 192 named geometries each, per fit, not independent samples per output K or paired view. Random n=12/24 has m=18/21/24 or m=36/42/48; each geometry has nested 0/⅓/⅔ known inputs. Never average those together to describe unpinned performance: on this n24 hold, **0 exact solutions at all recorded K in all six fits without known inputs**. At K128, with 8 true inputs, STRM 130/389 and Pair 446/422 per seed out of 576; Attention 0/0. With 16, STRM 401/512, Pair 574/571, Attention 3/1. This is conditionally solving from facts and given structure, not the unpinned task. For chain pairs only the first RHS changes. Chain H is length, W is the number of variable slots including inert zeros, and K is observed sequential updates. H≥24 has no exact whole pair in this anchor, despite some correct far outputs.

## Check the archived measurements

The exact completed test banks and actual emitted answers are stored as compact NPZ files. Published names retain the actor and fit seeds; they contain **only** the closed synthetic anchor, no still-unused tuned hold, account data, provider secrets, optimizer snapshots, absolute run logs or fresh test-generation authority. Model checkpoint hashes and exact training/operator settings are in [receipt.json](receipt.json). Verifying these answers does not rerun training or inference.

    python verify.py
    gzip -dc metrics.csv.gz > /tmp/r25-anchor-metrics.csv
    mkdir -p /tmp/r25-anchor-figures
    python plot_r25_anchor_summary.py --metrics /tmp/r25-anchor-metrics.csv --metrics-sha 306237a2c7e23afd719f3f7eb2dd301cda76d410b0082034cc6e0f0f49dc211b --out /tmp/r25-anchor-figures

The scoring replay uses Python and NumPy and checks all 599,040 actual returned words and the plotted whole/far metrics against original counts. Figure re-render requires Matplotlib; platform fonts may change raster bytes. The exact native CPU [entry points](native-source/) document how the evidence was made but are **not a standalone refit package**: they require the pinned dependency graph, original training/DEV registry and training files, and exact checkpoint files (hashes given, not included here). The base graph model operators were released earlier in the repository's [E11 package](../e11-steps/EVIDENCE.ru.md). These are different trained weights from that historical phase.
