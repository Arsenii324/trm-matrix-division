# E18: fixed noiseless pinned chains
This is the closed E18 study, separate from the frozen E11 rollout and the 64-call cross-task report. The finite inputs use single paths with H=12/24/64. Models are compared using common test caps and separately with measured CPU budgets.

- [Russian results and setup](report.ru.md).
- [All 144 pooled aggregate rows](held-pooled.csv) and [H64 anonymous fit ranges](h64-anonymous-fit-ranges.csv). A pooled denominator counts observations over three fitted weights on the same board bank, not independent new geometries.
- [Held whole/far curve PNG](held-curves.png), data backed. Run python3 plot_and_check.py to check counts; add --png rebuilt.png if Matplotlib is installed.
- [CPU timing medians](cpu-timing.csv) and [common CPU budget selection](cpu-common-budget.json). Timings are for one anonymized fitted weight per actor, not an all-seed latency interval.
- [Training protocol](../../../experiments/E18/plan.md), [ramp protocol](../../../experiments/E18/ramp-prelock.md), and [training-source reference](../../../experiments/E18/train.py). Native source preserves the shape/algorithm; private bank/fit identifiers, original raw and checkpoints are not included. This is not a standalone reproduction of the original training run.
- [Synthetic CUDA smoke notebook](../../../experiments/E18/device-smoke/E18-synthetic-CUDA-smoke.ipynb) with [CPU-only qualification](../../../experiments/E18/device-smoke/CPU-CHECK.json). No GPU performance or model accuracy result follows from this smoke test.

The original 3 fit records are summarized rather than exported with identities. No provider, account or execution metadata is required to use the public aggregate results.
