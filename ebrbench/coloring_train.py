"""Fit compact EBR, STRM and TRM from random initialization on GRAM."""
import argparse
import copy
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .coloring_data import REGIMES, REPEATS, STRICT, grade, prepare
from .models import Recipe
from .runner import predict
from .tasks import Inputs, Targets
from .training import Trainer

SEEDS = (11, 29, 53)
MODELS = ("strm", "ebr", "trm")
SIZES = (8, 10)
UPDATES = 960
INTERVAL = 120
CYCLES = 4
DEV_SEED = 2105
TEST_SEED = 2106


def inputs(graphs, split):
    n = graphs.shape[-1]
    return Inputs(f"gc{n}", split, torch.from_numpy(graphs).float(),
                  torch.full((len(graphs), n), -1, dtype=torch.long))


@dataclass(frozen=True)
class TrainingData:
    inputs: Inputs
    train: Targets


def training_data(adj, y):
    return TrainingData(inputs(adj, "train"), Targets(torch.arange(len(adj)), torch.from_numpy(y).long()))


class RecordedTrainer(Trainer):
    """Audit the actual batches returned by the existing trainer."""
    def batches(self):
        for ix, labels in super().batches():
            self.draws.append(ix.numpy().copy())
            yield ix, labels

    def save_trace(self, out):
        return {}


def state_digest(model):
    digest = hashlib.sha256()
    for k, v in model.state_dict().items():
        digest.update(k.encode())
        digest.update(v.detach().numpy().tobytes())
    return digest.hexdigest()


def fit(job, *, trainer_class=RecordedTrainer, train_segments=None, split_root=None):
    root, regime, n, seed, name = job
    torch.set_num_threads(1)
    split = (split_root or root) / "data" / f"{regime}_{n}.npz"
    with np.load(split, allow_pickle=False) as panel:
        # Test matrices are never read by the training worker.
        adj, target, dev = panel["train"], panel["y"], panel["dev"]
    out = root / "runs" / f"{regime}_{n}" / f"{name}_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    recipe = Recipe(f"gc{n}", name, "compact", train_segments=train_segments)
    trainer = trainer_class(recipe, training_data(adj, target), seed)
    trainer.draws = []
    initial = state_digest(trainer.model)
    dev_inputs = inputs(dev, "dev")
    best_key, best_state = None, None
    history, losses = [], []
    start = time.monotonic()
    for step in range(1, UPDATES + 1):
        losses.append(trainer.update())
        if step % INTERVAL:
            continue
        answer = predict(trainer.model, dev_inputs, DEV_SEED, CYCLES).bits
        ok, conflicts = grade(dev, answer)
        history.append(dict(step=step, mean_loss=float(np.mean(losses[-INTERVAL:])),
                            solved=int(ok.sum()), conflicts=int(conflicts.sum())))
        key = (int(ok.sum()), -int(conflicts.sum()), step)
        if best_key is None or key > best_key:
            best_key = key
            best_state = copy.deepcopy(trainer.model.state_dict())
    seconds = time.monotonic() - start
    final = state_digest(trainer.model)
    if final == initial or len(trainer.draws) != UPDATES:
        raise RuntimeError("Training did not run as specified")
    draws = np.stack(trainer.draws)
    np.save(out / "batches.npy", draws.astype(np.int32), allow_pickle=False)
    torch.save(trainer.model.state_dict(), out / "final.pt")
    torch.save(best_state, out / "dev.pt")
    meta = dict(model=name, vertices=n, regime=regime, seed=seed, cycles=CYCLES,
                parameters=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
                initial_sha256=initial, final_sha256=final,
                training_sha256=hashlib.sha256(adj.tobytes() + target.tobytes()).hexdigest(),
                batches_sha256=hashlib.sha256(draws.astype("<i4").tobytes()).hexdigest(),
                train_graphs=len(adj), dev_graphs=len(dev), unique_seen=len(np.unique(draws)),
                batch=draws.shape[1], updates=UPDATES, seconds=round(seconds, 3),
                dev_step=best_key[-1], history=history, torch=str(torch.__version__), numpy=np.__version__)
    meta.update(trainer.save_trace(out))
    (out / "train.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{regime} n={n} {name} seed={seed}  {seconds:.1f}s  best dev "
          f"{best_key[0]}/{len(dev)} at {best_key[-1]}", flush=True)
    return meta


def train(root, workers, regimes=REGIMES):
    regimes = tuple(dict.fromkeys(regimes))
    repeated = any(r in REPEATS for r in regimes) or any((root / "data").glob("draw*_*.npz"))
    strict = any(r in STRICT for r in regimes) or any((root / "data").glob("strict*_*.npz"))
    for n in SIZES:
        panels = prepare(root / "data", n, REPEATS if repeated else (), STRICT if strict else ())
        print(n, {r: panels[r] for r in regimes}, flush=True)
    jobs = [(root, regime, n, seed, model) for regime in regimes
            for n in SIZES for model in MODELS for seed in SEEDS]
    if workers == 1:
        logs = list(map(fit, jobs))
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            logs = list(pool.map(fit, jobs))
    for r in regimes:
        for n in SIZES:
            for seed in SEEDS:
                pair = [m for m in logs if (m["regime"], m["vertices"], m["seed"]) == (r, n, seed)]
                if len(pair) != len(MODELS) or len({(m["training_sha256"], m["batches_sha256"]) for m in pair}) != 1:
                    raise ValueError(f"Unmatched inputs or batches for {r}/{n}/{seed}")
    print(f"Finished {len(logs)} independent fits, all paired batches match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--regimes", nargs="+", choices=(*REGIMES, *REPEATS, *STRICT), default=REGIMES,
                       help="Fit only these series, retaining other saved runs.")
    group.add_argument("--repeat-subsets", action="store_true",
                       help="Fit five new independent size-matched draws per size.")
    group.add_argument("--repeat-disjoint", action="store_true",
                       help="Fit five size-matched whole-class splits disjoint from test per size.")
    args = parser.parse_args()
    selected = STRICT if args.repeat_disjoint else REPEATS if args.repeat_subsets else args.regimes
    train(args.out.resolve(), args.workers, selected)
