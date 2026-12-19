# F36: causal-prefix convergence supervision

Archived finite-state experiment comparing three training settings on RESET and
PARITY programs: full-row convergence measurement, prefix-restricted
measurement, and no convergence BCE. The amount of training is matched; this
is a supervision comparison, not a new inference architecture. The original
familiar panel and the separately frozen confirmation panel are kept distinct.

The strongest result is a separation: complete useful trajectories at long
query positions were often missing even when an endpoint was right; a
same-pool energy selector cannot create the missing ones. The prefix-only
variant did not systematically beat removing the auxiliary objective across
both fits. Both candidate coverage and native energy ranking are reported.

[Russian report](report.ru.md) · [exact original raw boards and score receipts](archived-boards-and-proofs.zip) ·
[scope and provenance](PROVENANCE.json) · [actual finite code](source/) ·
[bounded fixed-trajectory diagnostics](diagnostics/).

The portable cold grader takes the archived fixture; it does not use or require
weights, a GPU, a private account, or a new training/inference job:

```sh
f=repro/2026-12-19/finite-state/F36-prefix-supervision
python "$f/portable_F36_verify.py" "$f/archived-boards-and-proofs.zip"
```

The training/reference sources preserve the actual objective intervention and
its checked inference. Their original project imports are not a promise of
standalone retraining. The additional positional/reset-age diagnostics reuse
archived candidates; they are not new test data or evidence of mechanism by
mere correlation.
