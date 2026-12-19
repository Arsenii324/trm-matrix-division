#!/usr/bin/env python3
"""Train the three fixed E10 path operators on their one published E07 bank."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch

from run import NET, new_actor
from verify import RECEIPT, MODELS, SEEDS, arrsha, checked, require, state_sha

FULL_UPDATES = 12800
BATCH = 48


def state(m):
    return {k: v.detach().contiguous().cpu().numpy() for k, v in m.state_dict().items()}


def same_start(name, seed, n):
    torch.manual_seed(seed)
    m = new_actor(name)
    info = RECEIPT["fits"][f"{name}-{seed}"]
    schedule = np.random.default_rng(349100 + seed).integers(n, size=(FULL_UPDATES, BATCH))
    require(state_sha(state(m)) == info["native_initial_state_sha256"], "historical initialization fingerprint mismatch")
    require(arrsha(schedule) == info["index_batch_sha256"], "historical training draws fingerprint mismatch")
    return m, info, schedule


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "Default: test all nine original RNG initialization and minibatch-order fingerprints; no optimizer. "
        "To explicitly fit one arm from scratch provide --model, --seed, --updates and --out (new .npz). "
        "Training follows the frozen 12,800-step cosine schedule even when requesting a shorter prefix."
    ))
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--updates", type=int, default=0, help="0 checks starting state and draw order only")
    p.add_argument("--out", type=Path)
    o = p.parse_args()
    if not 0 <= o.updates <= FULL_UPDATES:
        p.error(f"updates must be from 0 to {FULL_UPDATES}")
    if o.updates and not (o.model and o.seed and o.out and o.out.suffix == ".npz" and not o.out.exists()):
        p.error("training needs one known --model, --seed and a new --out ending in .npz")
    if not o.updates and o.out:
        p.error("--out is only for an explicitly requested fit")
    torch.set_num_threads(1)
    np0 = checked(RECEIPT["frozen_roles"]["train-E07"])
    models = [o.model] if o.model else MODELS
    seeds = [o.seed] if o.seed else SEEDS
    for name in models:
        for seed in seeds:
            m, spec, sched = same_start(name, seed, len(np0["y"]))
            print(f"{name}-{seed}: exact archived initialization and {sched.size:,} indexed draws", flush=True)
            if not o.updates:
                continue
            x = NET.graph_tensors(np0, "train")
            y = torch.from_numpy(np0["y"]).long()
            lr0 = spec["peak_lr"]
            opt = torch.optim.AdamW(m.parameters(), lr=lr0, weight_decay=.01)
            for k in range(1, o.updates + 1):
                m.train()
                opt.param_groups[0]["lr"] = lr0 * (.2 + .4 * (1 + math.cos(math.pi * (k - 1) / FULL_UPDATES)))
                opt.zero_grad(set_to_none=True)
                ix = torch.from_numpy(sched[k - 1])
                loss = m.loss(x.batch(ix), y[ix])
                require(bool(torch.isfinite(loss)), f"nonfinite train loss at update {k}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                if k == o.updates or k % 800 == 0:
                    print(f"{name}-{seed}: {k}/{o.updates}, loss={loss.item():.6f}", flush=True)
            weights = state(m)
            identity = state_sha(weights)
            with o.out.open("xb") as f:
                np.savez_compressed(f, **weights)
            if o.updates == FULL_UPDATES:
                expect = spec["state_sha256"]
                print(f"terminal state SHA-256 {identity}; native terminal same={identity == expect}")


if __name__ == "__main__":
    main()
