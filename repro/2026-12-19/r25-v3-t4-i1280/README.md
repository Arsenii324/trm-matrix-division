# R25 MIX60 V3: what the trained models do with and without observed bits

Actual continued GraphSTRM, Attention EBR and Pair EBR on two Tesla T4 lanes, seeds 11 and 29. Each of the six fits advanced from optimizer i640 to i1280 using the exact same historical source lineage and its own original Adam/RNG state. This is the n24 random 3-XOR public-source experiment, not the separate n12 one-size zero-pin experiment.

## Exact whole-valid results

At K64 without active pins, Pair gets 2 and 1 legal DEV witnesses out of 288; GraphSTRM and Attention get none for either seed. Eight or sixteen given bits is a different conditional problem. At eight given bits GraphSTRM shows a large seed difference. More K is not a general cure. The same geometry is reused across pin views, so those views are not independent.

| K | Split | Family | Seed | 0 given | 8 given | 16 given |
|---:|---|---|---:|---:|---:|---:|
| 64 | TRAIN | strm | 11 | 0/288 | 269/288 | 286/288 |
| 64 | TRAIN | strm | 29 | 0/288 | 207/288 | 252/288 |
| 64 | TRAIN | pairs | 11 | 2/288 | 221/288 | 287/288 |
| 64 | TRAIN | pairs | 29 | 3/288 | 218/288 | 286/288 |
| 64 | TRAIN | attention | 11 | 0/288 | 0/288 | 0/288 |
| 64 | TRAIN | attention | 29 | 0/288 | 0/288 | 14/288 |
| 64 | DEV | strm | 11 | 0/288 | 276/288 | 287/288 |
| 64 | DEV | strm | 29 | 0/288 | 188/288 | 256/288 |
| 64 | DEV | pairs | 11 | 2/288 | 216/288 | 287/288 |
| 64 | DEV | pairs | 29 | 1/288 | 212/288 | 286/288 |
| 64 | DEV | attention | 11 | 0/288 | 0/288 | 1/288 |
| 64 | DEV | attention | 29 | 0/288 | 0/288 | 15/288 |
| 128 | DEV | strm | 11 | 0/288 | 276/288 | 286/288 |
| 128 | DEV | strm | 29 | 0/288 | 207/288 | 256/288 |
| 128 | DEV | pairs | 11 | 2/288 | 215/288 | 287/288 |
| 128 | DEV | pairs | 29 | 1/288 | 213/288 | 286/288 |
| 128 | DEV | attention | 11 | 0/288 | 0/288 | 1/288 |
| 128 | DEV | attention | 29 | 0/288 | 0/288 | 9/288 |

## Exact release scope

- [Per-m integer counts](results/per_m.csv), [pooled within-seed counts](results/pooled.csv), [locked source and compute description](results/configuration.json). Each cell has 96 named geometries and one evolving path. Report whole validity separately from satisfied clauses and correct free bits. TRAIN is a fixed subset of exposed training cases. DEV is separate but previously used; it is not the final hold.
- [All 108 original bit-packed output arrays](raw/) and [the six corresponding synthetic scored panels](panels/). The panels are exact subset replays of the registered generator, and contain only synthetic formulas and their references. The stored integer IDs index the original fixed registered role pool. Prediction words and references share row order; observed bits are explicitly clamped.
- [Independent NumPy-only score replay](verify_saved.py), which checks full-rank positive and deliberately corrupted witnesses, all ordered saved words, 540 cell rows and 180 pooled rows. Run with Python plus NumPy. No training, GPU or notebook account is needed to verify the released measurements.
- [Literal V1/V2 native runners and their published dependencies](source/) from the exact [E11 source revision](https://github.com/Arsenii324/trm-matrix-division/tree/563b42c5b1d4eef7cc82c81f3da2c56347b115b4). Runners are present for method inspection and reproduction of the registered settings, not for fetching any private parent. STRM uses V1; Attention and Pair use V2. Direct GraphSTRM and energy descent do not have equal FLOPs at the same K.
- The original full provider archive, i640/i1280 weights, optimizer state, RNG snapshots, live provider data, private mount paths, credentials, notes, and not-yet-released held experiments are not part of this public packet. There is no claim of general SAT, noisy decoding, cryptographic efficacy, or asymptotic scaling.
