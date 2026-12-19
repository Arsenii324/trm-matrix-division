# E18 primary replay: fixed anchored paths

These are the complete physical prediction tapes behind the [already-published
E18 summary](../e18-pinned/README.md), not a new experiment. For each of three
models, three archived training fits and three path lengths (12, 24, 64),
the frozen and development-tuned policies were evaluated on the same pair bank:
54 trajectories, 192 independently named paired geometries per length, and
eight physically evaluated recurrent stops. The checked 165,888 words and
their two views must not be interpreted as independent new data points.

The release preserves the position-level binary words, clock and physical
call receipts, actual pre-test development choices, fit identities by checksum,
named-split audit, and the original independent grading. No checkpoint,
optimizer state, GPU, third-party account, or retraining is required to
recheck the archived predictions.

- [Raw words and frozen decisions](evidence/held/)
- [Actual paired inputs](evidence/data/), [final selector](evidence/selection.json),
  and [signed development metadata](evidence/runs/)
- [Exact per-fit and pooled rows](evidence/cold-held-curves.csv) and
  [original independent proof](evidence/cold-held-proof.json)
- [Complete identities and exclusions](MANIFEST.json)

From the repository root, with Python 3.11+ and NumPy:

```sh
python repro/2026-12-19/e18-primary/verify.py
```

Add `--custody-only` to validate the release, original fit/selection receipt
chain, and prior public table without importing NumPy. Full replay independently
checks the recorded pinned-path words using the already-public original
cold grading primitive and compares the seed-level tallies. It does not
rerun model inference or training, certify unseen test families, or prove that
equal update counts equal elapsed compute. Hashes of the original fitted model
bytes are present; the weights themselves are not.
