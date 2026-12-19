"""Reproduce the fixed GRAM test with the published EBR weights and NetworkX DSATUR."""
import argparse
import hashlib
import sys
from pathlib import Path
from urllib.request import urlopen

import networkx as nx
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "experiments/S05/ebr"))
from models.energy import EnergyConfig, EnergyReasoner

TEST = "https://huggingface.co/datasets/CUN-bjy/graph-coloring/resolve/08d5f1f8791a532cfb48fac88660e285fc72d857"
WEIGHTS = "https://huggingface.co/wxingxu/ebr/resolve/da0172a51409281079094bb5f6d19b5bdc1c44bb/graph-coloring"
SHA256 = {
    "gc8.npy": "e04461d25ee508bd228b335114a2a507c3e77dfc354273c54fd2d83706736681",
    "gc10.npy": "97815d8cf86ef714b0a8aae8c4e055e3cbd80cc1dce7096d25dce143da441b9c",
    "gc8.pth": "0014171682b385586aa8c47e9ccf16d3eabba1c12d76b54b4875fadc0bfa0ece",
    "gc10.pth": "700ecf9f8ba974050e01716642c746a21b3c62f5c1790f9520d99f7a87de7d6f",
}


def checked_file(path, url):
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=90) as stream:
            data = stream.read(60_000_000)
    if hashlib.sha256(data).hexdigest() != SHA256[path.name]:
        raise ValueError(f"Unexpected file contents: {path}")
    if not path.exists():
        path.write_bytes(data)
    return path


def load_ebr(path, length, seed):
    # The release predates the renaming of convergence fields and removal of the unused Q head.
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    arch = checkpoint["config"]["arch"]
    config = {k: v for k, v in arch.items() if k in EnergyConfig.model_fields}
    config.update(seq_len=length, vocab_size=6, forward_dtype="float32", energy_compile=False,
                  descent_wrapper_compile=False, explore_reuse_prefix=False,
                  convergence_threshold=arch["rest_halt_tau"], convergence_temperature=arch["rest_halt_temp"],
                  convergence_window=arch["rest_halt_moves"])
    torch.manual_seed(seed)
    model = EnergyReasoner(config)
    state = {k.removeprefix("model."): v for k, v in checkpoint["ema"]["shadow"].items()
             if k not in ("model.inner.q_head.weight", "model.inner.q_head.bias")}
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.no_grad()
def trace(model, tokens, n):
    """Observe all 84 readouts in one trajectory. No solution labels or retries."""
    data = {"inputs": tokens, "labels": torch.full_like(tokens, -100)}
    carry = model.initial_carry(data)
    colors = []

    def observe(module, args, state):
        decoded = model.inner.decode(state).argmax(-1)[:, :n]
        colors.append((decoded - 3).to(torch.int8).numpy())

    handle = model.inner.level.register_forward_hook(observe)
    try:
        for _ in range(model.config.halt_max_steps):
            carry, out = model(carry, data)
            expected = out["logits"].argmax(-1)[:, :n].numpy() - 3
            np.testing.assert_array_equal(colors[-1], expected)
    finally:
        handle.remove()
    return np.stack(colors)


def run(cache, out, n, seed):
    inputs = checked_file(cache / f"gc{n}.npy", f"{TEST}/graph-coloring-{n}/test_adjacencies.npy")
    adj = np.load(inputs, allow_pickle=False)
    i, j = np.triu_indices(n, 1)
    tokens = torch.from_numpy(adj[:, i, j].astype(np.int32) + 1)
    weights = checked_file(cache / f"gc{n}.pth", f"{WEIGHTS}/gc{n}.pth")
    model = load_ebr(weights, tokens.shape[1], seed)
    predictions = []
    for batch in tokens.split(32):
        predictions.append(trace(model, batch, n))
        print(f"EBR {n} (seed {seed}): {sum(p.shape[1] for p in predictions)}/{len(adj)}", flush=True)

    dsatur = []
    for matrix in adj:
        colors = nx.coloring.greedy_color(nx.from_numpy_array(matrix), strategy="DSATUR")
        dsatur.append([colors[v] for v in range(n)])
    np.savez_compressed(out / f"predictions_{n}_s{seed}.npz", adj=adj, dsatur=np.array(dsatur, dtype=np.int8),
                        ebr=np.concatenate(predictions, axis=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Local copies or directory for pinned downloads")
    parser.add_argument("--out", type=Path, required=True, help="Directory for replay outputs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Inference seeds only")
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    print("torch", torch.__version__, "networkx", nx.__version__, "numpy", np.__version__)
    for seed in args.seeds:
        for size in (8, 10):
            run(args.cache, args.out, size, seed)
