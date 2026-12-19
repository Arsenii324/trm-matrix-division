# R25 GraphSTRM causal training controls: two fixed 2×2 experiments

Tiny reproducibility projection for the exact small noiseless planted n24 GraphSTRM experiments. No learned state or optimizer is shipped. Run python3 -B verify.py with NumPy to check the signed printed constraints, visible pins, every observed whole/clause/free-bit count and both preregistered aggregate tables without any model or accelerator.

1. Initial state seed × indivisible native training tape (rows init29/53, columns tape29/53): **649, 2; 695, 3** out of 1296.
2. Same init53; presentation D (rows; m, ordered formula indexes and observed-view presentations) × S (columns; real train K and per-update Torch RNG): **695, 700; 504, 3**. S29 − S53 is −0.39 percentage points under D29 and +38.66 under D53. The joint D53/S53 condition collapses. Neither group alone suffices under the other tested combination; does not identify which part of the presentation/step group is responsible. This is not a pure order-only swap.
3. At i640→1280 in row 2 the DEV outcomes evolve 415→695, 565→700, 239→504, 397→3; observed TRAIN 354→673, 534→680, 203→514, 432→6. No zero-pin solves on the preregistered DEV cap set; no protected test was opened. A crossing swapped the entire tape from the start, not only after i640.

Each primary denominator is 144 fixed random DEV geometries (48 each at m36/42/48), crossed with three nested observed-bit levels (0/8/16) and three repeated readouts K32/64/128 on one physical trajectory. Do not treat 1296 events as independent. TRAIN observer uses a separate fixed slice of TRAIN. Physically observed caps beyond the primary set are all retained in the raw arrays and CSV.

## Files
- [Signed compact words and matching synthetic N48 inputs per m](literal-words.npz): small packed raw witness words for every exact frozen observed cap; anonymized synthetic geometry order only, no source IDs.
- [Complete grouped count CSV](by-cell.csv): full witnesses, clauses and free bits, exact denominators. Experimental aliases share literally identical original readouts, rather than duplicate data.
- [Training recipes, age/roles, calls, checksums and two exact tables](EVIDENCE.json).
- [Four fixed exact experiment tapes](train-tapes.npz): columns [m, 8 formula ordinals within m, 8 view numbers, K, RNG]. The mixed tapes are literally first 17 columns of D and last two columns of S. These ordinals are on the original larger bank (unshipped), not the fixed N48 projection. No final weights, optimizer state or full bank is in this public projection, so it regrades data but does not retrain the native actors by itself.
- [Standalone CPU literal grader](verify.py). No hosted runtime, costs or new optimizer action.

Native source: graph-adapted GraphSTRM, not the untouched author token port; literal source and original fit fingerprints in EVIDENCE.json. Both CPU trials used fresh init, native tied recurrence, B8, last G8 differentiable, K16–22 in training, 1280 updates of the 2560 schedule; the physical clocks and effective sample counts are listed per stored age. D/S effects are conditional on fixed toy families and the two registered tapes.
