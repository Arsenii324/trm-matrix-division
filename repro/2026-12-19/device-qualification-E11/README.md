# Historical device validation for the public E11 sources

This is archived verification, not a new job or a claim that a complete
trainer was ported. All tests are against the
[public frozen E11 operator/checkpoint family](https://github.com/Arsenii324/trm-matrix-division/tree/563b42c5b1d4eef7cc82c81f3da2c56347b115b4/repro/2026-12-19/e11-steps/evidence).

| Previously observed device and fixture | What worked | What did not |
|---|---|---|
| PyTorch CPU vs actual Apple MPS, seed 11, strict B8/K12 | All three frozen actors passed the predeclared inference check; the recorded CPU/MPS batch medians were STRM 5.53/78.85 ms, Attention EBR 18.45/136.77 ms, Pair EBR 3.35/27.32 ms | None took a native training update on MPS: the released loss required FP64 Stablemax. The inference timing applies only to this fixture. |
| JAX CPU vs actual Apple Metal device METAL:0 (not CPU fallback), Attention EBR only | The translated FP32 one-step force/HVP check passed at five common states, under the measured fixed α64. Warmed compiled K8 was 5.77 ms Metal vs 10.59 ms CPU, four measurements per runtime | Strict raw K8 replay failed on both JAX backends (23/1,296 vs 19/1,296 logits outside tolerance), but neither changed argmax. No long-run or native full-loss training claim. |
| Separate wider PyTorch CPU/Tesla T4 fixture | Some individual actor/shape cells passed; the predeclared tolerance was preserved | Wider Attention cells did change stable free bits. This is not Metal evidence or a test of a later Kaggle JAX run. |

[Original archived receipts](evidence/) · [actual source](source/) ·
[manifest](MANIFEST.json). Run
`python repro/2026-12-19/device-qualification-E11/verify.py` to validate the
saved file identities and interpretation without requiring any accelerator,
JAX or Torch. It does not execute the benchmarks. The original source
interfaces are preserved; they need the matching public model sources and,
for the optional raw equivalence comparisons, their original fixtures drawn
from those sources. The raw transfer arrays, runtimes, package environments
and infrastructure logs are intentionally not mirrored here.

Historical Apple dependencies are described in [Apple's Metal JAX guide](https://developer.apple.com/metal/jax/)
and [jax-metal 0.1.1 release metadata](https://pypi.org/project/jax-metal/0.1.1/).
This report does not imply support on another OS/JAX version or under the scope
of a pending Kaggle run.
