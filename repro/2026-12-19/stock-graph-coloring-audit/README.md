# Stock graph-coloring checkpoint audit

These were small fixed-cohort replays of released checkpoints. No model was
trained, no new graph solver is included, and there is no STRM graph-coloring
result in this release.

The archived 10-vertex panel has 192 graphs: 181 are vertex relabelings of a
training graph, and the 11 remaining rows span only 10 isomorphism classes.
The 8-vertex panel is similarly exposed: 251 of 255 rows have a
training-isomorphic graph. These are good source-correctness controls, not
evidence of extrapolation to new graph families.

| GC10 recorded output | First legal | Native selected legal | Same-pool minimum energy legal |
|---|---:|---:|---:|
| EBR, one released fit, seed 0 | 192/192 | 192/192 | 192/192 |
| CRAM, same released fit, sampler seed 0 | 191/192 | 191/192 | 192/192 |
| CRAM, same released fit, sampler seed 1 | 192/192 | 191/192 | 192/192 |
| CRAM, same released fit, sampler seed 2 | 192/192 | 191/192 | 192/192 |

For CRAM the native selector is majority with the source energy tiebreaker;
minimum learned energy is a separate read of the same archived pool. Equal
candidate counts do not equal compute, stopping policy, or architecture. EBR
computed all four segments in this replay: picking an earlier recorded
segment does not measure an actual early-stop speedup.

- [Exact GC10 table](gc10-counts.csv), [saved words and original receipts](evidence/gc10/)
- [GC8 previously verified results and exposure evidence](evidence/gc8/)
- [Manifest](MANIFEST.json) and [offline regrade command](verify.py)

```sh
f=repro/2026-12-19/stock-graph-coloring-audit
python "$f/verify.py"
# Optional: use your copy of the exact official 10-vertex test adjacency file.
python "$f/verify.py" --adjacency /path/to/test_adjacencies.npy
```

The first command validates saved evidence and the printed table without a model
or NumPy. The second additionally checks conflicts, selector outcomes and
fixed-pool coverage from the recorded predictions on the exact hashed input
defined by the [pinned author dataset revision](https://huggingface.co/datasets/cun-bjy/graph-coloring/tree/08d5f1f8791a532cfb48fac88660e285fc72d857/graph-coloring-10).
It cannot generate new assignments or reproduce the training/isomorphism audit
without its original inputs. Those input arrays, weights, process logs and
model inference code are not copied here. Reference methods: [GRAM Appendix
C.2](https://arxiv.org/html/2605.19376v2#A3.SS2), [published EBR
evaluation](https://arxiv.org/html/2611.08977v1#A3), [CRAM Appendix
C.6](https://arxiv.org/html/2611.17309v2#A3.SS6).
