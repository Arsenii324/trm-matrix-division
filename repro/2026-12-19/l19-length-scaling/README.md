# L19: extending a trained recurrence to longer pinned paths

This release contains one fixed synthetic experiment, not a general solver. Three E10-family models (Graph STRM, Attention EBR, Pair EBR) were continued on paths of 6, 12, or 24 equations, using three frozen parent-fit identities per model. The same 48 pairs of test inputs per length are graded at 13 lengths. Both views must be right, and differ only in the first equation's RHS. Ambient width stays at 145 sites; known isolated sites are inert. Model steps are not matched compute.

- [Report and figures (Russian)](report.ru.md)
- [Exact integer counts by fit, length, and physical visit](metrics/cold-held-main-counts.csv)
- [Native numerical procedure and code](../../../experiments/L19/plan.md)
- [Manifest](MANIFEST.json) and [the exact archived inputs, words, fit receipts, and CPU timing](words-and-fixtures.zip)

From the repository root, with Python 3.11+ and NumPy:

```sh
python repro/2026-12-19/l19-length-scaling/verify.py
```

Add `--custody-only` to check file/selector/output hashes without NumPy. The full command independently checks the registered pinned path and counts archived binary words. It also checks the fixed-free-position and compact-width numerical companion cells. It does not retrain the networks, rerun their latent trajectories, recover the original optimizer, or certify every earlier source-exposure exclusion. Original fit-source and terminal-receipt identities are frozen; model weights, optimizer state, transient logs, and the large redundant derived JSON are not part of this release. The scientific source is included to audit the original implementation, not as a turnkey hardware run with private dependencies.

The descriptive leave-one-training-length-out check is replayable without training:

```sh
python experiments/L19/loot_l19.py --csv repro/2026-12-19/l19-length-scaling/metrics/cold-held-main-counts.csv \
  --csv-sha "$(shasum -a 256 repro/2026-12-19/l19-length-scaling/metrics/cold-held-main-counts.csv | cut -d' ' -f1)" \
  --output /tmp/l19-loot-replay.json
```

The previous within-length ceiling and the occasionally degraded later readouts are both preserved. Neither absolute length nor test/train ratio is claimed as a scaling law.
