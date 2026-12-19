"""Read-only checkpoint replay for the three matched compact coloring EBR protocols."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .coloring_data import grade
from .coloring_segments import CAP, PANELS, check, run_path
from .coloring_train import (
    CYCLES,
    DEV_SEED,
    SEEDS,
    SIZES,
    TEST_SEED,
    inputs,
    state_digest,
)
from .models import Recipe, build
from .runner import predict

METHODS = ("base", "carry", "reset")
DEPTHS = (4, 8, 12, 16)


def checkpoints(model, test):
    """Fixed readouts with the same draw per graph and no re-ranking, early stopping or label checks."""
    before = torch.get_rng_state()
    values = []
    normal = model.segments
    check(normal == 1, "default decoding budget changed")
    try:
        # Keep the original loader chunk sizes and test random-number stream.
        for depth in DEPTHS:
            model.segments = depth // CYCLES
            result = predict(model, test, TEST_SEED, CYCLES)
            check(bool((result.work == depth).all()), "incorrect decoding depth")
            values.append(result.bits)
    finally:
        model.segments = normal
    check(torch.equal(before, torch.get_rng_state()), "reference decoding changed training RNG")
    return np.stack(values)


def evaluate_one(ref, out, p, n, seed, method, data):
    root = {"base": ref, "carry": out, "reset": out / "reset"}[method]
    folder = run_path(root, p, n, seed)
    meta = json.loads((folder / "train.json").read_text())
    check(
        (meta["regime"], meta["vertices"], meta["model"], meta["seed"]) == (p, n, "ebr", seed),
        "run ID mismatch",
    )
    cap = CAP if method == "carry" else None
    torch.manual_seed(seed)
    model = build(Recipe(f"gc{n}", "ebr", "compact", train_segments=cap))
    check(state_digest(model) == meta["initial_sha256"], f"initial parameters for {folder}")
    if method != "base":
        check(model.head.model.config.model_dump(mode="json") == meta["config"], f"configuration {folder}")
    test = inputs(data["test"], "test")
    dev = inputs(data["dev"], "dev")
    best = max(meta["history"], key=lambda r: (r["solved"], -r["conflicts"], r["step"]))
    check(meta["dev_step"] == best["step"], "validation selection")
    archive = {}
    for kind in ("final", "dev"):
        source = folder / f"{kind}.pt"
        model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True), strict=True)
        if kind == "final":
            check(state_digest(model) == meta["final_sha256"], f"weights {folder}")
        step = meta["updates"] if kind == "final" else meta["dev_step"]
        expected = next(row for row in meta["history"] if row["step"] == step)
        val = predict(model, dev, DEV_SEED, CYCLES).bits
        ok, errors = grade(data["dev"], val)
        check(
            (int(ok.sum()), int(errors.sum())) == (expected["solved"], expected["conflicts"]),
            f"validation replay mismatch {folder} {kind}",
        )
        pred = checkpoints(model, test)
        if method == "base":
            with np.load(ref / f"predictions_{p}_{n}.npz", allow_pickle=False) as old:
                np.testing.assert_array_equal(pred[0], old[f"ebr_{seed}_{kind}"])
        archive[kind] = pred
        archive[kind + "_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    archive["depths"] = np.array(DEPTHS)
    archive["test_sha256"] = hashlib.sha256(data["test"].tobytes()).hexdigest()
    dest = out / "predictions" / f"{p}_{n}"
    dest.mkdir(parents=True, exist_ok=True)
    name = f"{method}_{seed}.npz"
    np.savez_compressed(dest / (name + ".tmp.npz"), **archive)
    (dest / (name + ".tmp.npz")).replace(dest / name)
    return [int(grade(data["test"], pred)[0].sum()) for pred in archive["final"]]


def evaluate(ref, out, regimes, methods, available=False, resume=False):
    torch.set_num_threads(1)
    completed = 0
    for p in regimes:
        for n in SIZES:
            with np.load(ref / "data" / f"{p}_{n}.npz", allow_pickle=False) as panel:
                data = {k: panel[k] for k in ("dev", "test")}
            for method in methods:
                base = {"base": ref, "carry": out, "reset": out / "reset"}[method]
                for seed in SEEDS:
                    path = run_path(base, p, n, seed)
                    if available and not (path / "train.json").is_file():
                        continue
                    dest = out / "predictions" / f"{p}_{n}" / f"{method}_{seed}.npz"
                    if resume and dest.exists():
                        with np.load(dest, allow_pickle=False) as f:
                            if (
                                all(
                                    f[k + "_sha256"].item()
                                    == hashlib.sha256((path / f"{k}.pt").read_bytes()).hexdigest()
                                    for k in ("dev", "final")
                                )
                                and np.array_equal(f["depths"], DEPTHS)
                                and f["test_sha256"].item()
                                == hashlib.sha256(data["test"].tobytes()).hexdigest()
                            ):
                                continue
                    scores = evaluate_one(ref, out, p, n, seed, method, data)
                    completed += 1
                    print(f"{p} {n} {method} {seed}  {scores}", flush=True)
    print(f"Replayed {completed} trainings, two checkpoints per training.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--regimes", nargs="+", choices=PANELS, default=PANELS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--available", action="store_true", help="Only evaluate finished trainings")
    parser.add_argument("--resume", action="store_true", help="Skip predictions for already replayed weights")
    args = parser.parse_args()
    evaluate(
        args.reference.resolve(), args.out.resolve(), args.regimes, args.methods, args.available, args.resume
    )
