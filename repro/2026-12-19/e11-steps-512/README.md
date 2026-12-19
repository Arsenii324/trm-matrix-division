# E11 frozen chain trajectories through K=512

The three previously trained E11 graph operators are evaluated on the *original* two public, isolated no-reuse path panels: H=12 and H=24 actual equations. A panel is 64 independently generated geometries, each evaluated twice (base and only the first RHS flipped); the same 64 geometries are used for each of the three pre-existing train seeds 11, 29 and 53. One trajectory per model/input, no exit selection, no restarts and no retraining. The original readout only restores the already observed bits. The two outputs are complete-pair success and last-free-bit-pair success; success requires both views. The 192 denominator counts geometry-by-fit observations, not 192 independent geometric cases. The figures show the range across fits, not statistical confidence intervals.

| Panel | Model | At K128: complete / far | At K512: complete / far |
|---|---|---:|---:|
| H12 | STRM | 86 / 148 | 56 / 77 |
| H12 | Pair EBR | 147 / 147 | 144 / 144 |
| H12 | Attention EBR | 34 / 78 | 32 / 83 |
| H24 | STRM | 15 / 29 | 9 / 12 |
| H24 | Pair EBR | 5 / 12 | 20 / 35 |
| H24 | Attention EBR | 0 / 5 | 0 / 4 |

There are no complete paired H24 Attention EBR successes anywhere from K=1 to 512; some endpoints are correct. H24 Pair gained 17 and lost 2 complete pairs between the two specified budgets. H12 STRM's loss is not shared evenly by fit: seed 11 stayed 55, seed 29 fell from 3 to 0, and seed 53 from 28 to 1. None of these test visits sets a stopping policy. This is inference extrapolation of frozen shorter-train models, not a result about length-tuned optima.

- STRM and Pair EBR: [H12](E11-K512-H12-direct-pair.png), [H24](E11-K512-H24-direct-pair.png).
- Attention EBR: [H12](E11-K512-H12-attention.png), [H24](E11-K512-H24-attention.png).
- [All 512 physical updates, fit counts and pooled counts](decisions-by-update.csv); seed 0 labels pooled rows.
- [Complete compact packed decisions, H12](H12-sign-words.npz) and [H24](H24-sign-words.npz).
- [Raw shape, timing and comparison receipts](receipt.json).

**Platform and budget.** These are uninterrupted Linux CPU K1–512 reruns, not extensions by splicing in the Mac runs. In every cell the separate same-device K128 calculation matches the corresponding Linux K512 prefix at the float level. The public original E11 Mac start-byte hashes for EBR differ, as do some unobserved predicted signs in the archived Mac prefix; even exact sign agreement (Pair H12) does not imply identical float trajectories. At K128 the reported historical Mac aggregate agrees except one H12 STRM complete pair (87 vs 86). Each full cell actually calls the actor 2,048 times (2 views × 2 batches of 32 × 512), plus 512 calls for the independent prefix check. K is not equal FLOPs across models. Exact private portable artifacts also retain full run logs and 16 sampled margin snapshots; only packed decision words, clocks and validation receipts are mirrored here to avoid duplicating bulk.

**Reproduce.** The immutable [original E11 release](../e11-steps/) provides the exact frozen weights, checkpoint manifests, input banks and historical K1–128 sign references. This directory adds no new test inputs. Invoke **python verify.py** from this directory with NumPy to cold-grade the 1,179,648 output words and all 12,288 table rows. For example **python run.py pairs 24 11 /tmp/pairs-H24-s11.npz** runs the exact public native E11 operator at the new cap using PyTorch and independently checks a direct K128 prefix. This entry point does not train, select task outcomes or touch existing release data. Results depend on recorded CPU/backend numerics. The original upstream licenses are retained in the original checked-in source tree.
