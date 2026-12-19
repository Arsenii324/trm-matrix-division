"""Restart the compact EBR at every update on exactly the graph occurrences used by carry."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
import torch

from .coloring_segments import CAP, MATCH, PANELS, check, run_path
from .coloring_train import SEEDS, SIZES, UPDATES, RecordedTrainer, fit


def read_trace(folder):
    """Reconstruct every active occurrence independently from offers and previous stops."""
    with np.load(folder / "trace.npz", allow_pickle=False) as trace:
        active, segment, halted = (trace[k] for k in ("active", "segment", "halted"))
    offered = np.load(folder / "batches.npy", allow_pickle=False)
    check(offered.shape == active.shape == segment.shape == halted.shape == (UPDATES, 48), "shape mismatch")
    check(halted.dtype == bool and active.dtype == np.int32, "invalid trace types")
    resets = np.ones_like(halted)
    resets[1:] = halted[:-1]
    expected = offered.copy()
    steps = np.ones_like(segment)
    for i in range(1, len(active)):
        expected[i] = np.where(resets[i], offered[i], expected[i - 1])
        steps[i] = np.where(resets[i], 1, steps[i - 1] + 1)
    np.testing.assert_array_equal(expected, active)
    np.testing.assert_array_equal(steps, segment)
    check(segment.max() <= CAP and halted[segment == CAP].all(), "segment cap violated")
    meta = json.loads((folder / "train.json").read_text())
    check(meta["active_sha256"] == hashlib.sha256(active.tobytes()).hexdigest(), "trace digest mismatch")
    check(meta["verified_transfers"] == int((~resets).sum()), "unverified transfers")
    check(meta["segment_counts"] == np.bincount(segment.ravel())[1:].tolist(), "segment histogram mismatch")
    return active


class ResetTrainer(RecordedTrainer):
    """Keep the one-segment baseline optimizer and stochastic draws. Replay indices, including duplicates."""

    def __init__(self, recipe, panel, seed, *, schedule):
        super().__init__(recipe, panel, seed)
        check(self.model.train_segments == self.model.segments == 1, "replay must reset at every update")
        check(schedule.ndim == 2 and schedule.shape[1] == 48, "incorrect replay batch size")
        check(schedule.min() >= 0 and schedule.max() < len(self.labels.y), "invalid replay indices")
        self.schedule = torch.as_tensor(schedule, dtype=torch.long)
        self.draws = []

    def batches(self):
        ix = self.schedule[self.step]
        self.draws.append(ix.numpy().copy())
        yield ix, self.labels.y[ix]

    def update(self):
        loss = super().update()
        c = self.model.carry
        ix = self.schedule[self.step - 1]
        ids = c.current_data["inputs"]
        check(bool(c.halted.all() and (c.steps == 1).all()), "replay did not reset")
        check(torch.equal(ids, ix[:, None] * ids.shape[1] + torch.arange(ids.shape[1])), "wrong graph order")
        check(torch.equal(c.current_data["labels"], self.labels.y[ix]), "wrong target order")
        return loss

    def save_trace(self, out):
        return {
            "train_segments": 1,
            "eval_segments": 1,
            "verified_transfers": 0,
            "schedule": "carry_active",
            "config": self.model.head.model.config.model_dump(mode="json"),
        }


def reset_one(job):
    reference, root, regime, n, seed = job
    carry = run_path(root, regime, n, seed)
    ctrl = run_path(root / "reset", regime, n, seed)
    original = run_path(reference, regime, n, seed)
    base = json.loads((original / "train.json").read_text())
    paired = json.loads((carry / "train.json").read_text())
    for key in MATCH:
        check(base[key] == paired[key], f"baseline mismatch for {key}")
    schedule = read_trace(carry)
    if not (ctrl / "train.json").exists():
        fit(
            (root / "reset", regime, n, seed, "ebr"),
            split_root=reference,
            trainer_class=partial(ResetTrainer, schedule=schedule),
        )
    result = json.loads((ctrl / "train.json").read_text())
    for key in MATCH:
        expected = paired["active_sha256"] if key == "batches_sha256" else paired[key]
        check(result[key] == expected, f"{ctrl} differs in {key}")
    check(result["config"] == dict(paired["config"], halt_max_steps=1), "unmatched configuration")
    np.testing.assert_array_equal(schedule, np.load(ctrl / "batches.npy", allow_pickle=False))
    return f"{regime} n={n} seed={seed}  active={result['unique_seen']}  identical schedule"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Directory holding the carry runs")
    parser.add_argument("--regimes", nargs="+", choices=PANELS, default=PANELS)
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    ref, root = a.reference.resolve(), a.out.resolve()
    check(ref not in (root, root / "reset") and a.workers >= 1, "choose separate output and positive workers")
    jobs = [(ref, root, p, n, seed) for p in dict.fromkeys(a.regimes) for seed in SEEDS for n in SIZES]
    print(f"Replaying {len(jobs)} schedules using {a.workers} workers", flush=True)
    if a.workers == 1:
        for i, job in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {reset_one(job)}", flush=True)
    else:
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(reset_one, job) for job in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                print(f"[{i}/{len(jobs)}] {future.result()}", flush=True)


if __name__ == "__main__":
    main()
