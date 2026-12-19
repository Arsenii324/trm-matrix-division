# R25: where the Pair EBR candidate pipeline loses correct answers

This historical, already-exposed DEV diagnostic concerns one frozen seed-29 Pair EBR fit after 640 updates, not a held comparison or tuning result. All
scores in a column use the same fixed four-start pool; the main experiment still
uses its first, original deterministic random start. There are 32 independent
named synthetic DEV geometries at the fixed n=24, m=36 setting, with eight
observed active variables per geometry.

| Physical steps | First start | Min normalized energy | Pool contains a valid word |
| ---: | ---: | ---: | ---: |
| 32 | 15/32 | 16/32 | 23/32 |
| 64 | 14/32 | 17/32 | 20/32 |
| 128 | 15/32 | 16/32 | 17/32 |

At K128 five pools have both valid and invalid candidates, below the six-pool
interpretation threshold. On the first path, seven observed correct-to-incorrect
transitions all occurred while the native normalized energy decreased. These
are observed transitions and a fixed-pool selection check, not a causal or
generalization claim.

[Detailed report (Russian)](report.ru.md) · [Numeric archive](evidence/) ·
[Provenance](MANIFEST.json) · [historical capture source](observe_frozen.reference.py).

Run the independent grading without Torch or the model checkpoint:

```sh
python repro/2026-12-19/r25-pair-observer/verify.py
```

The released file contains only the 32 previously used synthetic development
inputs (including offline grading labels), not the full original bank. The
private parent population, trained weights, operational logs, and later
held evaluation are not included. The source reference documents the
historical capture and is not a stand-alone training program.
