# F38: primary finite-state evidence

This is the actual raw evidence behind the already-published
[F38 summary](../F38.ru.md), not a new experiment or a re-tuned model.
It compares supervision position separately from training horizon on
fixed RESET/PARITY programs, not a SAT-solving benchmark.

The archived test has 384 program families, four literal variants per
family, and two initial states per variant (3,072 input views). The six
frozen fit checkpoints, two seeds for each of three training schedules,
are read at five physical horizons (K4, K8, K16, K32, K64). A fit is not a
new independent program family. The data preserve per-candidate normalized
energy, the ordered alternatives, and the exact operand/state traces, so
coverage, terminal answers, and same-trajectory selection can be regraded
independently.

- [Exact checked inputs](held/inputs.npz) and [input receipt](held/input-only.json)
- [Recorded model outputs and independent counts](held/observations/)
- [Training qualification, budget and matching receipts](qualification/)
- [Original finite modeling and measurement procedures](source/)
- [SHA-256 inventory](manifest.sha256) and [provenance](PROVENANCE.json)

Run without model weights, training access, or a GPU:

```sh
python repro/2026-12-19/finite-state/F38-evidence/verify.py
```

This reuses the already-public [archived grader](../F38-replay-reference.py)
by its exact identity rather than copying the same file again. The original
model weights, private framing notes, and operational sources outside this
experiment are not included. Replay verifies stored answers, not training
or model inference from scratch.
