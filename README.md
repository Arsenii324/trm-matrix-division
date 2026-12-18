# SAPFIR 05A · Recursive and energy-based reasoning

This is the public code snapshot for a small synthetic benchmark study. The adapters compare SimpleTRM-style recurrent updates, EBR-style latent energy descent, and CRAM-inspired pair-energy search. The adapters change the input representation and decoding for the benchmark; they are not claims about the authors’ original benchmark results.

## Run the standalone smoke check

```sh
python3 scripts/probe.py
```

This standard-library check measures satisfiability in a tiny synthetic 3-CNF sample and checks whether shuffling permutation operators changes the requested state. It runs on CPU and does not train a model or report benchmark performance.

`ebrbench/` contains the model, training, and decoding adapters for two research panels with 16 variables. The tensor code uses Python 3.11+, PyTorch 2.8, NumPy, PyYAML, and Pydantic 2. The original frozen banks, trained checkpoints, and run evidence are not part of this snapshot. Consequently, the frozen-panel loader and original experiment replays are not standalone. After installing the dependencies, run `python3 -m unittest discover -s tests` for a synthetic-tensor CPU check of the three adapters. Inference computes one candidate assignment per example; the evaluator checks constraints directly rather than matching an arbitrary reference assignment. Recurrent calls, energy gradients, and site proposals are distinct work units.

## Upstream code

The selected upstream files in `experiments/S05/` retain their respective licenses. The public adapters use these files locally; no external model or account is required for the standalone smoke check.

- [Tiny Recursive Models](https://github.com/SamsungSAILMontreal/TinyRecursiveModels), architectural reference.
- [Energy-Based Reasoners](https://github.com/wwillchen/ebr/tree/5036bda850a3db12f0db381935d1a4cbbfda9c30), MIT.
- [CRAM](https://github.com/Prefrontal-AI/CRAM/tree/62bbe830c7d6f87f2ba18f30a28039258b986454), Apache 2.0.
