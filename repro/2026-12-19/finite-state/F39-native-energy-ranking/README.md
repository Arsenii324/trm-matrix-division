# F39 · Rank already-attained RESET/PARITY prefixes

This retrospective regrades the exact original finite-state F38 prediction pools; it does not train a model, alter a proposal, or use a new blind test. At query position 43 and K32, with four actual saved visits per input, the seed-29 later-label checkpoint already had a correct candidate for 763/768 RESET and 708/768 PARITY input variants; choosing the last visit gave 758/768 and 697/768, while minimizing the native normalized scalar gave 112/768 and 3/768. Seed 53 gave 768/768 under all three choices. Each cell has 96 distinct geometries, four variants and two starts; 768 is not the independent-geometry count.

The age-only control is fit on the other geometry folds without labels. It is a diagnostic about preference for earlier snapshots, not a new inference policy. In the future-only nuisance intervention, candidate prefixes were identical, but the selected visit/validity could change. Neither conclusion validates an alternative ranker on unseen problems.

- `PRELOCK.md` is the original retrospective protocol.
- `RESULT.json` preserves every scientific cell of the original receipt; private host resource counters are left out.
- `original_analysis.py` is the exact reference source. Its original transport ZIP is not duplicated: `verify.py` maps its 14 required data members to the already released, byte-identical [F38 evidence](../F38-evidence/held/).
- `python verify.py` verifies source, existing data and exact headline receipts. `python verify.py --reanalyze` recomputes all scientific fields from the existing frozen NumPy words and scores. Neither route opens current project data or calls a model.
