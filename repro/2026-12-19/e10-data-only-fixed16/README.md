# E10 data-only: fixed 16-site GraphSTRM comparison

This audit asks whether the original GraphSTRM recipe keeps its high score when
only its **training cases** change from pinned chain cases to matched named
random parity cases. It is not a scaling benchmark: exactly 16 physical sites,
six noiseless ternary rows, ten given true bits, six unknown bits, and a
unique completion for every case.

One identical seed and optimizer tape were used for each native CPU fit,
through 12,800 updates. Each new training record keeps the original row's pins,
complete target, and tape position; only the six named clause incidences and
their corresponding RHS are changed. This does not claim uniformity over
unconditional random formulas. Masked variable/factor routing and all training
settings are unchanged; this is the E09/E11 project GraphSTRM, not a stock
unmodified SimplerTRM benchmark. The released configuration records the fixed
B48, K8/G4, optimizer, precision, and source version.

At fixed native K=8, the exact whole-word scores are **1533, 1241, 1489, 1522
out of 1536** for chain→chain, chain→random, random→chain, and random→random.
On the same random test cases the changed training cohort adds 282 successes
and loses one, +18.29 percentage points. At K=16 both fits reach 1536/1536 on
chain cases, but all four settings degrade by K=128 versus K=8. See the 22
measured taps in [the exact count CSV](results/exact_by_K.csv) and
[the curve](results/curves.svg). These are measurements of the same carried
trajectory, not separate restarts and not best-over-depth choices.

The random fixture is relatively easy given ten pins: on 1508/1536 cases all
six unknown positions can be exposed by successive singleton support.
On the remaining 28, the K=8 scores are 0 versus 17. This small, descriptive
stratum does not establish a general computational procedure. No uncertainty
statement here treats cases as independently trained seeds.

## Contents and exact source

- [Configuration and public source receipts](configuration.json). The pinned
  historical [source revision](https://github.com/Arsenii324/trm-matrix-division/tree/563b42c5b1d4eef7cc82c81f3da2c56347b115b4)
  fixes the E09/E11 source; [the original ordered training-only input](https://github.com/Arsenii324/trm-matrix-division/blob/563b42c5b1d4eef7cc82c81f3da2c56347b115b4/repro/2026-12-19/e11-steps/evidence/data/train-E07.npz)
  was byte-matched on A, b, known, y and pos.
- [Safe test-corpus contract](fixtures.json) and exact synthetic test arrays:
  chain/random input and separate truth, 1536 rows per domain. Random rows
  retain the corresponding chain row's known bits and teacher; their inherited
  depth tag is not a propagation-depth measurement of the random graphs.
- Four immutable native bit traces and [verify_fixed_public.py](verify_fixed_public.py).
  `python3 verify_fixed_public.py` requires only NumPy and reproduces the CSV
  from those saved outputs, not from model training or inference.
- K8 TRAIN/DEV monitor aggregates are separate evidence and not part of TEST.

This candidate includes no private source locations, account metadata,
checkpoints, optimizer, RNG states, application configuration, or live systems.
The cohort was held out during this experiment and prelocked; if this candidate
is published, it is no longer a hidden holdout for future tuning.
