# F34: does extending the same finite-state trajectory from 32 to 64 updates help?

Same frozen RESET/PARITY programs, same seed-specific draws, same width 65 and model. This is not a new fit, a fresh external validation set, or a token-by-token propagation theorem. The four measured branches are two training seeds of original width-extended stock-dense EBR and the separate dynamic conditional-snapshot partial-force architecture. The original source-bounded continuation budgets differ (+640 vs +560); their conditional-versus-stock gap is not an architecture-only or matched-training-time claim.

## Exact whole-prefix validity on registered visits

Each per-seed cell below has 144 observations (24 independent program geometries × 3 registered variants × 2 initial bits). The fourth stored variant is not part of this primary metric. The target position and physical width differ: the former changes the number of required correct prefix bits. Native scalar selection and oracle coverage are evaluated on the *same saved visits* as fixed-last. No stopping point was selected after scores.

| Seed | Model | Program | Query pos | Fixed last at 32 | Fixed last at 64 | Native min at 64 | Correct in pool at 64 |
|---:|---|---|---:|---:|---:|---:|---:|
| 29 | conditional-snapshot-token-rms | RESET | 35 | 105 | 107 | 24 | 117 |
| 29 | conditional-snapshot-token-rms | RESET | 59 | 0 | 0 | 0 | 0 |
| 29 | conditional-snapshot-token-rms | PARITY | 35 | 68 | 72 | 13 | 73 |
| 29 | conditional-snapshot-token-rms | PARITY | 59 | 0 | 0 | 0 | 2 |
| 29 | stock-dense | RESET | 35 | 5 | 9 | 3 | 11 |
| 29 | stock-dense | RESET | 59 | 0 | 0 | 0 | 0 |
| 29 | stock-dense | PARITY | 35 | 3 | 3 | 3 | 5 |
| 29 | stock-dense | PARITY | 59 | 0 | 0 | 0 | 0 |
| 53 | conditional-snapshot-token-rms | RESET | 35 | 141 | 142 | 127 | 142 |
| 53 | conditional-snapshot-token-rms | RESET | 59 | 1 | 1 | 1 | 1 |
| 53 | conditional-snapshot-token-rms | PARITY | 35 | 144 | 144 | 135 | 144 |
| 53 | conditional-snapshot-token-rms | PARITY | 59 | 0 | 0 | 0 | 0 |
| 53 | stock-dense | RESET | 35 | 14 | 15 | 10 | 19 |
| 53 | stock-dense | RESET | 59 | 0 | 2 | 1 | 2 |
| 53 | stock-dense | PARITY | 35 | 25 | 24 | 25 | 30 |
| 53 | stock-dense | PARITY | 59 | 0 | 0 | 0 | 0 |

At position 35, the conditional model can produce a correct prefix while native scalar selection can miss it (seed 29 RESET: 107 fixed-last versus 24 selected at 64). At position 59 the two conditional fits almost never produce a complete correct prefix in this sample, so a better selector alone cannot repair most of those cases. Stock at position59 is also near floor, including seed53 RESET's two successes at 64. This is evidence for both ranking and candidate-generation limits in distinct strata, not proof that longer horizons can never help.

## Reproducibility boundary

- [Counts](counts.csv) cover 64 original comparison rows at 32 and 64 calls. [Provenance](provenance.json) preserves original hashes and native physical clocks (level compute versus additional scoring).
- [Archived inputs](inputs.npz) are the exact evaluated program subset, not new examples. Each [raw file](raw/) copies all four discrete word variants and scalar scores at 4/8/16/32/64 plus the matching original earlier four readouts. The native output token IDs for the two Boolean states are 1 and 2, not byte values 0 and 1. Full prior-latent arrays and model states remain private.
- [verify_words.py](verify_words.py) is the independent score-only procedure. It checks the original saved prefix words/scalars and rebuilds all 64 integer rows. Original native cold verification also checked early hidden query states; this compact public projection does not re-execute that model/state check.
