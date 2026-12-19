# SAPFIR 05A · Recursive and energy-based reasoning

This is the public code snapshot for a small synthetic benchmark study. The adapters compare SimpleTRM-style recurrent updates, EBR-style latent energy descent, and CRAM-inspired pair-energy search. The adapters change the input representation and decoding for the benchmark; they are not claims about the authors’ original benchmark results.

## Run the standalone smoke check

```sh
python3 scripts/probe.py
```

This standard-library check measures satisfiability in a tiny synthetic 3-CNF sample and checks whether shuffling permutation operators changes the requested state. It runs on CPU and does not train a model or report benchmark performance.

`ebrbench/` contains the model, training, and decoding adapters for two research panels with 16 variables. The tensor code uses Python 3.11+, PyTorch 2.8, NumPy, PyYAML, and Pydantic 2. The original adapter banks and trained checkpoints are not included. Separately released evidence for the fixed, synthetic studies is linked below. Consequently, the frozen-panel loader and original experiment replays are not standalone. After installing the dependencies, run `python3 -m unittest discover -s tests` for a synthetic-tensor CPU check of the three adapters. Inference computes one candidate assignment per example; the evaluator checks constraints directly rather than matching an arbitrary reference assignment. Recurrent calls, energy gradients, and site proposals are distinct work units.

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
