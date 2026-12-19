# SAPFIR 05A · Recursive and energy-based reasoning

This is the public code snapshot for a small synthetic benchmark study. The adapters compare SimpleTRM-style recurrent updates, EBR-style latent energy descent, and CRAM-inspired pair-energy search. The adapters change the input representation and decoding for the benchmark; they are not claims about the authors’ original benchmark results.

## Run the standalone smoke check

```sh
python3 scripts/probe.py
```

This standard-library check measures satisfiability in a tiny synthetic 3-CNF sample and checks whether shuffling permutation operators changes the requested state. It runs on CPU and does not train a model or report benchmark performance.

`ebrbench/` contains the model, training, and decoding adapters for two research panels with 16 variables. The tensor code uses Python 3.11+, PyTorch 2.8, NumPy, PyYAML, and Pydantic 2. The original adapter banks and trained checkpoints are not included. Separately released evidence for the fixed, synthetic studies is linked below. Consequently, the frozen-panel loader and original experiment replays are not standalone. After installing the dependencies, run `python3 -m unittest discover -s tests` for a synthetic-tensor CPU check of the three adapters. Inference computes one candidate assignment per example; the evaluator checks constraints directly rather than matching an arbitrary reference assignment. Recurrent calls, energy gradients, and site proposals are distinct work units.

## Training on the GRAM three-coloring panels

See the [six-page report in Russian](repro/2026-12-19/gram-coloring/pdf/SAPFIR_05A_coloring_local.pdf) and the [results, predictions and verification guide](repro/2026-12-19/gram-coloring/README.md). The [final](repro/2026-12-19/gram-coloring/weights/final.zip) and [validation-selected](repro/2026-12-19/gram-coloring/weights/dev.zip) checkpoints cover 234 compact fits and 156 additional EBR controls.

To regrade the saved answers with NumPy and NetworkX, run `python3 repro/2026-12-19/gram-coloring/verify.py`. Add `--replay` to recompute the predictions from all 780 checkpoints on CPU using the [pinned dependencies](repro/2026-12-19/gram-coloring/requirements.txt). Both modes accept `--data runs/gram/data` to use local GRAM arrays.

The compact EBR and STRM adapters also support `gc8` and `gc10`. A separate compact two-state TRM uses the [GRAM reference modules](experiments/S05/gram/README.md). All three read the same rows of the adjacency matrix and return one color per vertex. The run uses no pretrained weights. These are small CPU experiments, with different configurations from the published large models.

Run from this directory. The CPU runs used Python 3.12, PyTorch 2.13.0, NumPy 2.4.4, Pydantic 2.13.4, PyYAML 6.0.3 and NetworkX 3.7. ReportLab 4.4.10 is optional for the plot. The training command downloads the six pinned GRAM arrays if they are missing and writes to the selected output directory. Use a fresh directory to preserve prior results.

```sh
python3 -m ebrbench.coloring_train --out runs/gram --workers 3
python3 -m ebrbench.coloring_eval --out runs/gram
python3 scripts/verify_coloring.py --out runs/gram
python3 scripts/plot_coloring.py --out runs/gram --pdf runs/gram/figure.pdf
```

The primary comparison uses the final weights after 960 updates of 48 graphs. The secondary comparison uses the checkpoint with most validation graphs solved, then fewer conflicts, then the later checkpoint. Each fit records its actual batch indices. Test scoring checks the palette and every edge, with no repair or sampling of multiple answers.

For each labeled graph, training uses the lexicographically first valid target from the release. All three series retain the same GRAM test matrices and use training seeds 11, 29 and 53.

| Series | 8 vertices | 10 vertices | Sampling rule |
|---|---:|---:|---|
| `standard` | 1,853 | 1,388 | Hold out 10% of distinct training matrices for validation. |
| `matched` | 98 | 319 | Uniform sample without replacement from `standard` train, retaining its validation set. |
| `disjoint` | 98 | 319 | Remove all graphs isomorphic to any test graph, then hold out 10% of the remaining isomorphism classes. |

The control draws one subset per size with `np.random.default_rng([20261219, n])`, where `n` is the number of vertices. The same subset and target rows are used across models and seeds. Each `matched_*.npz` records the positions in the standard training set and the original GRAM row numbers. The matched and disjoint fits for each model and seed use identical initial weights and batch positions. Variation across training seeds does not measure uncertainty across different subsets.

Use `--regimes matched` on the training command to add just the 18 control fits to an existing two-series run. Then repeat evaluation, verification and plotting. With all three series there are 54 fits and 108 sets of neural predictions including the validation-selected checkpoints.

### Five additional random training subsets

The replication draws five subsets of 98 graphs from the 8-vertex training set and five of 319 from the 10-vertex training set. For draw `i` from 1 to 5 the generator is `np.random.default_rng([20261219, n, i])`. Each draw samples without replacement from the entire standard train. Graphs may reappear across draws. All models and training seeds use the same subset for a given size and draw. Training and validation settings are unchanged. The original `matched` pilot has its own RNG stream and stays outside the five-draw mean.

Run these commands after the original series to add 90 fits. Using only the first command in a fresh directory trains just the repeats. Reference comparisons are included when the previous fits are present.

```sh
python3 -m ebrbench.coloring_train --out runs/gram --workers 6 --repeat-subsets
python3 -m ebrbench.coloring_eval --out runs/gram
python3 scripts/verify_coloring.py --out runs/gram
python3 scripts/plot_coloring_repeats.py --out runs/gram --pdf runs/gram/repeats.pdf
```

In `repeat_summary.csv`, filter on `checkpoint=final` for the fixed 960-update comparison. Each draw's score averages the three training seeds. The reported `draw_sd_pp` is the sample standard deviation of those five means. The `within_draw_sd_pp` is the square root of the average of the five sample variances across training seeds. Both are in percentage points. The `with_pilot_mean_pct` column gives a separate six-draw sensitivity check. `subsets.csv` records structure counts and the number of shared training matrices for each pair of draws. The original `comparisons.csv` still describes the pilot only.

### Five additional structure-disjoint splits

The `--repeat-disjoint` command fits 90 additional models using five new splits per size. Each split starts with all distinct training matrices after exclusion of every graph isomorphic to a test graph. Both the training and validation sizes and their counts of isomorphism classes match the first disjoint experiment.

| Vertices | Eligible graphs | Train graphs / classes | Validation graphs / classes | Fixed test graphs |
|---:|---:|---:|---:|---:|
| 8 | 103 | 98 / 33 | 5 / 4 | 255 |
| 10 | 333 | 319 / 109 | 14 / 12 | 192 |

Split `i` from 1 to 5 uses its own `np.random.default_rng([20261106, n, i])`. Each proposal uniformly selects the original number of validation classes. The first proposal with exactly the original number of validation graphs is accepted. All remaining eligible graphs form the train set. Classes stay intact, and the original lexicographic matrix order is preserved within each partition. Each split is sampled independently from the same pool, so distinct training sets can overlap considerably. Model performance plays no role in the draw.

The first three commands also work in a fresh directory. To obtain the five-versus-five comparison and figure, use an output directory that also contains the previous `--repeat-subsets` fits.

```sh
python3 -m ebrbench.coloring_train --out runs/gram --workers 6 --repeat-disjoint
python3 -m ebrbench.coloring_eval --out runs/gram
python3 scripts/verify_coloring.py --out runs/gram --check-structures
python3 scripts/plot_coloring_disjoint.py --out runs/gram --pdf runs/gram/disjoint.pdf
```

`disjoint_summary.csv` reports the five disjoint split means, their SD, pooled within-split SD, and the mean gap in percentage points (random minus disjoint). The fixed-budget results are marked `final`. Both original pilot splits are excluded from this gap. The pilot disjoint score is preserved separately. `disjoint_splits.csv` reports overlaps and structure counts. Row manifests list the original GRAM indices for training and validation. The optional `--check-structures` flag uses NetworkX VF2++ to verify the recorded class labels against the adjacency matrices in the eligible pool and test set.

### Training state across compact EBR segments

The optional `train_segments=4` setting applies only to compact graph coloring. Each AdamW update still takes one segment of four descent steps with gradients through the final two steps. The pinned reasoner continues unfinished rows with their graph, target and detached latent trajectories. A row is replaced at convergence or after its fourth segment. The default comparison uses four inference steps in every arm.

The starting point is the completed 13-panel study above in `runs/gram`. Keep its checkpoints, original batch indices and splits in place. Use a separate output directory. Commands skip finished training runs in that directory.

```sh
python3 -m ebrbench.coloring_segments --reference runs/gram --out runs/segments --workers 7
python3 -m ebrbench.coloring_reset --reference runs/gram --out runs/segments --workers 7
python3 -m ebrbench.coloring_segment_eval --reference runs/gram --out runs/segments
python3 scripts/verify_coloring_segments.py --reference runs/gram --out runs/segments
```

In `base` the saved compact EBR restarts on every update. In `carry` the sampler offers those same graph IDs but only halted rows take new inputs. In `reset` the one-segment trainer restarts on the actual graph ID used by `carry` at each update and batch position. This last control uses the recorded training schedule only, with no transfer of predictions, weights or latent states. The three arms share initialization, data splits, validation schedule and optimizer budget. The main contrast is `carry_minus_reset_pp` in the final checkpoint at four inference steps. The schedule depends on the carry run. Fresh states also consume different random numbers during training.

The independent NumPy verifier reconstructs each row from the sampler and previous halt flags, matches the entire replay matrix, and grades the palette and edges. It writes `transfer_audit.csv`, `scores.csv`, `per_split.csv` and `summary.csv`. The latter separates the two single pilot splits, the standard split, the five random subsets and the five disjoint splits. The diagnostic budgets of 8, 12 and 16 steps apply identically to all arms. Checkpoints for those budgets are the same ones used at four steps.

## Verified finite research runs · 19 December 2026

Start with [the experiment index](repro/2026-12-19/README.md) or the [Russian methods report](repro/2026-12-19/l01-methods.ru.md). The [counts and rates](repro/2026-12-19/l01-results.csv) keep denominators and seeds explicit. The scratch evidence includes fixed noiseless XOR, definite-Horn closure, strictly binary 2-SAT, and finite state/composition controls; saved raw outputs can be regraded without model weights. Team-internal operational files, credentials, machine logs, and non-redistributable data are not included.

## Upstream code

The selected upstream files in `experiments/S05/` retain their respective licenses. The public adapters use these files locally; no external model or account is required for the standalone smoke check.

- [Tiny Recursive Models](https://github.com/SamsungSAILMontreal/TinyRecursiveModels), architectural reference.
- [Energy-Based Reasoners](https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30), MIT.
- [CRAM](https://github.com/Prefrontal-AI/CRAM/tree/62bbe830c7d6f87f2ba18f30a28039258b986454), Apache 2.0.

## Longer rollout results

- [E11 plots, exact K=64/128 tables, and plotting code](repro/2026-12-19/e11-steps/README.md)
- [R64 summary source, detailed report, and counts](repro/2026-12-19/r64-results/README.md)
- [E18 pinned-chain tuning, aggregate curves, timing and source](repro/2026-12-19/e18-pinned/README.md)
- [L19 fixed-path length scaling, saved raw words, and independent grader](repro/2026-12-19/l19-length-scaling/README.md)
- [R25 historical STRM chain preview: exact inputs, raw words and independent scoring](repro/2026-12-19/r25-strm-preview/README.md)
- [R25 Pair EBR development dynamics: fixed-start coverage, learned energy and raw traces](repro/2026-12-19/r25-pair-observer/README.md)
- [F38 frozen finite-state evidence and original scoring inputs](repro/2026-12-19/finite-state/F38-evidence/README.md)
