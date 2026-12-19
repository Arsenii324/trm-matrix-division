"""Paired training-only EBR carry experiment on the existing compact GRAM splits."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from .coloring_train import (
    CYCLES,
    REPEATS,
    SEEDS,
    SIZES,
    STRICT,
    UPDATES,
    RecordedTrainer,
    fit,
)

CAP = 4
PANELS = ("standard", *REPEATS, *STRICT, "matched", "disjoint")
MATCH = (
    "model",
    "regime",
    "vertices",
    "seed",
    "cycles",
    "parameters",
    "initial_sha256",
    "training_sha256",
    "batches_sha256",
    "train_graphs",
    "dev_graphs",
    "batch",
    "updates",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def detached(z):
    return not z.requires_grad and z.grad_fn is None


class SegmentTrainer(RecordedTrainer):
    """Check inputs to forward SXM after per-row resets, before either trajectory advances."""

    def __init__(self, recipe, panel, seed):
        super().__init__(recipe, panel, seed)
        self.draws = []
        self.rows = []
        self.previous = None
        self.inner = self.model.head.model.inner
        self.original_explore = self.inner.explore
        self.inner.explore = self._inspect_explore
        self.calls = 0

    def _inspect_explore(self, z, data, plan, reset, alpha):
        self.calls += 1
        check(detached(z), "latent still has an autograd history")
        keep = ~reset
        if self.previous is None:
            check(bool(reset.all()), "initial rows did not reset")
        else:
            prev_z, prev_challenger, prev_halted = self.previous
            check(torch.equal(reset, prev_halted), "reset mask drift")
            check(torch.equal(z[keep], prev_z[keep]), "latent changed across optimizer boundary")
            check(
                torch.equal(self.inner._challenger_z[:, keep], prev_challenger[:, keep]),
                "second SXM trajectory was not retained",
            )
        # Token IDs encode the training graph index and vertex. Check both this index and the label.
        ids = data["inputs"]
        n = ids.shape[1]
        active = ids[:, 0] // n
        check(torch.equal(ids, active[:, None] * n + torch.arange(n)), "mixed graph tokens")
        offered = torch.from_numpy(self.draws[-1])
        expected = offered if not self.rows else torch.where(reset, offered, self.rows[-1][0])
        check(torch.equal(active, expected), "wrong graph on a continued or reset row")
        check(self.inner.embed_tokens._bound is self.inputs, "wrong graph panel bound during training")
        check(torch.equal(data["labels"], self.labels.y[active]), "graph and target drifted apart")
        self.active = active
        return self.original_explore(z, data, plan, reset, alpha)

    def update(self):
        loss = super().update()
        check(self.calls == self.step, "expected one explored segment for each update")
        carry = self.model.carry
        z, challenger = carry.inner_carry.z, self.inner._challenger_z
        check(detached(z) and detached(challenger), "gradient spans two updates")
        check(bool(torch.isfinite(z).all() and torch.isfinite(challenger).all()), "nonfinite carry")
        prior = (
            torch.zeros_like(carry.steps)
            if not self.rows
            else torch.where(self.rows[-1][2], 0, self.rows[-1][1])
        )
        check(torch.equal(carry.steps, prior + 1), "segment counter invalid")
        check(not bool(((carry.steps >= CAP) & ~carry.halted).any()), "segment cap not enforced")
        self.rows.append((self.active.clone(), carry.steps.clone(), carry.halted.clone()))
        self.previous = (z.clone(), challenger.clone(), carry.halted.clone())
        return loss

    def save_trace(self, out):
        del self.inner.explore
        active, segment, halted = (torch.stack(col).numpy() for col in zip(*self.rows))
        active = active.astype("<i4")
        segment = segment.astype(np.uint8)
        np.savez_compressed(out / "trace.npz", active=active, segment=segment, halted=halted)
        counts = np.bincount(segment.ravel(), minlength=CAP + 1)[1:].tolist()
        check(len(counts) == CAP and min(counts) > 0, "not all segment positions were exercised")
        return {
            "train_segments": CAP,
            "eval_segments": self.model.segments,
            "segment_counts": counts,
            "verified_transfers": sum(counts[1:]),
            "early_halts": int((halted & (segment < CAP)).sum()),
            "unfinished": int((~halted[-1]).sum()),
            "active_unique": int(np.unique(active).size),
            "active_sha256": hashlib.sha256(active.tobytes()).hexdigest(),
            "config": self.model.head.model.config.model_dump(mode="json"),
        }


def run_path(root, panel, n, seed):
    return root / "runs" / f"{panel}_{n}" / f"ebr_{seed}"


def train_one(job):
    reference, root, regime, n, seed = job
    base = run_path(reference, regime, n, seed)
    out = run_path(root, regime, n, seed)
    prior = json.loads((base / "train.json").read_text())
    check((prior["updates"], prior["cycles"], prior["batch"]) == (UPDATES, CYCLES, 48), "reference budget")
    if not (out / "train.json").exists():
        fit(
            (root, regime, n, seed, "ebr"),
            trainer_class=SegmentTrainer,
            train_segments=CAP,
            split_root=reference,
        )
    current = json.loads((out / "train.json").read_text())
    for key in MATCH:
        check(current[key] == prior[key], f"{out} differs in {key}")
    check(current["train_segments"] == CAP and current["eval_segments"] == 1, "wrong segment setting")
    np.testing.assert_array_equal(np.load(out / "batches.npy"), np.load(base / "batches.npy"))
    for filename in ["final.pt", "dev.pt", "trace.npz"]:
        check((out / filename).is_file(), f"missing {filename}")
    return (
        f"{regime} n={n} seed={seed}  segments={current['segment_counts']}  active={current['active_unique']}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--regimes", nargs="+", choices=PANELS, default=PANELS)
    args = parser.parse_args()
    ref, root = args.reference.resolve(), args.out.resolve()
    check(ref != root and args.workers >= 1, "choose separate output and positive workers")
    jobs = [(ref, root, p, n, seed) for p in dict.fromkeys(args.regimes) for seed in SEEDS for n in SIZES]
    print(f"Starting {len(jobs)} matched fits with {args.workers} workers", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(train_one, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(jobs)}] {future.result()}", flush=True)


if __name__ == "__main__":
    main()
