# R25: early frozen STRM chain check

This is one already-observed preview, not the later held evaluation, a tuned result, or a method comparison. The Graph STRM variant was trained from scratch only on the small synthetic random n=24 training panel. The seed 29 checkpoint after 1,280 updates was selected before looking at chains. The test supplied one fixed noiseless anchored path per example, as paired versions that differ only at the first RHS. There are 96 independently named pairs per length; the ambient tensor width is 81. One native trajectory ran to K160, with 13 physical readouts and no selection by truth.

| Number of equations | Complete pair at every recorded K | Both far bits at every recorded K | Both first bits at K160 |
|---:|---:|---:|---:|
| 12 | 0/96 | 0/96 | 57/96 |
| 24 | 0/96 | 0/96 | 61/96 |
| 36 | 0/96 | 0/96 | 54/96 |

The model sometimes reads the local signal but this single random-only fit did not transport it to the far end. Sampling only the registered readouts cannot exclude correctness between them. The 7,488 stored numerical returns are paired repeated observations, not 7,488 independent geometries. This preview was not used for hyperparameter choice and is excluded from the final held cohort.

[All recorded physical visits](steps.csv) · [Raw returns and exact fixtures](evidence/) · [Dated protocol and frozen source hashes](evidence/protocol.json) · [Native actor call excerpt](frozen_actor_excerpt.py) · [Manifest](MANIFEST.json).

To verify the saved words on Python 3.11+ with NumPy, without Torch or any model weights:

```sh
python repro/2026-12-19/r25-strm-preview/verify.py
```

The check recomputes equation satisfaction and independently reconstructs the answers on the archived anchored paths. The original weights, operational logs, and unrelated or later-evaluation inputs are not included.
