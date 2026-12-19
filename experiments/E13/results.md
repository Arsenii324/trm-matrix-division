# E13 · The fixed pair-energy port speeds up batched inference, not single-item latency

**Same E10 weights, same formulas, same registered return caps.** Pair EBR's 16 gradients return 4,607/4,608 witnesses vs STRM's 12 calls returning 4,608/4,608. At batch 64 the pair port is **1.49–1.51× faster by paired seed medians**, and it wins all 24 same-seed timing comparisons. At batch 1 with the exact cached native initial states, its P50 is **3.92 ms vs 3.89 ms** for STRM; P90 **4.61 vs 4.46 ms**. There is no single-item speed advantage here. The cost/accuracy result is specific to these pinned specialist implementations, not to choosing a general reasoner.

| Fit seed | STRM cap 12, 1,536 formula wall | Pair EBR cap 16, same panel wall | Median paired STRM / pair | Pair wins |
|---|---:|---:|---:|---:|
| 11 | 0.4911 s | 0.3290 s | 1.495× | 8/8 |
| 29 | 0.4918 s | 0.3236 s | 1.507× | 8/8 |
| 53 | 0.4907 s | 0.3246 s | 1.496× | 8/8 |

Eight measured sweeps after warm-up, with each arm leading precisely four times per seed. The 24 ratios span 1.454–1.618; restricting to one method order or the other yields medians of 1.496 and 1.503. The timing includes the unchanged production draw/decode and proof-digest overhead, but excludes load and independent grading. One CPU thread on M2 Pro, while the unrelated serial E09 fit continued, sampled 40.83–67.87% system idle, 57–59% free memory and no thermal/performance warning. These are batch wall times; about 0.32 vs 0.21 ms per formula is throughput, not per-request latency.

The single-item probe spreads 24 formula IDs equally across dependency depths, uses all three fits and four counterbalanced sweeps (288 timing samples per model, not independent test inputs). It preserves the exact batch-64 Gaussian tensor row, starts timing after that tensor is available, and independently requires agreement with the saved predictions; **zero/576** returned words differed. Treat this as already-constructed, warm model latency. It does not measure application service or online start-generation overhead.

The one-vote accuracy gap corresponds to one hard formula for one of three fits on **already-exposed E10**. Every exact original result was reproduced and independently graded by constructing equation parities and checking observation pins. A replay does not establish accuracy equivalence. There are **1,216 vs 16,601 parameters** and different task inputs and update dynamics: the pair port uses counts of observed pins with explicit local graph structure, the STRM port uses raw observed inputs fed to attention neighborhoods. This is a credible batched advantage for this port; a claim about why it wins needs a structural/rate/readout/compute match and fresh topology. [Plan](plan.md) · [Reader](runtime.py) · [all raw timings, model and test identities](../../artifacts/E13/raw.json).
