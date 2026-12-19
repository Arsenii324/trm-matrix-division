# E18 synthetic CUDA smoke

This measures hardware/kernel suitability only, not model accuracy, reproduction, or the real E18 rollout. The fabricated noiseless pinned paths have H=12/24/64 free sites, two anchors and H ternary rows. No data, private files, models, packages, or accounts are downloaded or loaded. Requires installed PyTorch with SDPA math backend.

- GPU: open `E18-synthetic-CUDA-smoke.ipynb` in a GPU-enabled runtime and run the sole cell, or paste all of `e18_synthetic_device_smoke.py` into a notebook cell. It rejects a CPU-only runtime. It emits device name/capability plus CPU↔CUDA checks, event/wall times, peak PyTorch allocation and peak above resident inputs, per H, batch and step window. Only float32 math SDPA is timed; BF16 is queried, not tested. No speed/accuracy claim transfers to the trained model or fused kernels.
- Local CPU functional check: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 -B e18_synthetic_device_smoke.py --cpu-check`. CPU only is not a GPU result.
