"""Recompute the three-way compact EBR comparison from saved data, traces, and predictions (NumPy only)."""

import csv
import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

SEEDS = (11, 29, 53)
DEPTHS = (4, 8, 12, 16)
SIZES = (8, 10)
METHODS = ("base", "reset", "carry")
CONTRASTS = (("carry", "reset"), ("reset", "base"), ("carry", "base"))
GROUPS = {
    "standard": ["standard"],
    "random": [f"draw{i}" for i in range(1, 6)],
    "strict": [f"strict{i}" for i in range(1, 6)],
    "pilot_random": ["matched"],
    "pilot_strict": ["disjoint"],
}
TEST = {
    8: (255, "e04461d25ee508bd228b335114a2a507c3e77dfc354273c54fd2d83706736681"),
    10: (192, "97815d8cf86ef714b0a8aae8c4e055e3cbd80cc1dce7096d25dce143da441b9c"),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k, v in row.items()}
            )


def verify_schedule(offered, active, steps, halted, replay):
    """Derive the source row of each example from the last previous halting event."""
    require(all(x.shape == offered.shape for x in (steps, halted, active, replay)), "inconsistent shape")
    require(halted.dtype == bool, "expected boolean halt events")
    tick = np.arange(len(steps))[:, None]
    fresh = np.ones_like(halted)
    fresh[1:] = halted[:-1]
    starts = np.maximum.accumulate(np.where(fresh, tick, 0), axis=0)
    np.testing.assert_array_equal(steps, tick - starts + 1)
    np.testing.assert_array_equal(active, offered[starts, np.arange(offered.shape[1])])
    np.testing.assert_array_equal(replay, active)
    require(steps.max() <= 4 and halted[steps == 4].all(), "row continued past segment 4")
    require((steps > 1).any(), "no transfers")
    return fresh


def grade(graph, answers):
    """Grade every undirected edge once, with any permutation of the three colors."""
    require(answers.shape == graph.shape[:2] and answers.dtype.kind in "iu", "bad prediction array")
    row, i, j = np.nonzero(np.triu(graph.astype(bool), k=1))
    conflicts = np.bincount(row, weights=(answers[row, i] == answers[row, j]), minlength=len(graph)).astype(
        int
    )
    return (conflicts == 0) & np.isin(answers, [0, 1, 2]).all(axis=1), int(conflicts.sum())


def inspect_run(meta, paths, data, p, n, seed):
    for method, m in meta.items():
        require((m["regime"], m["vertices"], m["seed"], m["model"]) == (p, n, seed, "ebr"), "identity")
        expected = sha256(data["train"].tobytes() + data["y"].tobytes()).hexdigest()
        require(m["training_sha256"] == expected and m["train_graphs"] == len(data["train"]), "training set")
        require(
            m["dev_graphs"] == len(data["dev"]) and (m["cycles"], m["updates"], m["batch"]) == (4, 960, 48),
            "budget",
        )
        require(m["initial_sha256"] != m["final_sha256"], "unchanged weights")
        require([r["step"] for r in m["history"]] == list(range(120, 961, 120)), "history")
        require(np.isfinite([r["mean_loss"] for r in m["history"]]).all(), "loss")
        best = max(m["history"], key=lambda x: (x["solved"], -x["conflicts"], x["step"]))
        require(best["step"] == m["dev_step"], "incorrect validation checkpoint")
    for key in (
        "parameters",
        "initial_sha256",
        "training_sha256",
        "train_graphs",
        "dev_graphs",
        "torch",
        "numpy",
    ):
        require(len({m[key] for m in meta.values()}) == 1, f"unmatched {key} in {p} {n} {seed}")
    a, b = meta["carry"], meta["reset"]
    require(
        (a["train_segments"], b["train_segments"], a["eval_segments"], b["eval_segments"]) == (4, 1, 1, 1),
        "caps",
    )
    require(
        a["config"] == dict(b["config"], halt_max_steps=4) and b["config"]["halt_max_steps"] == 1, "config"
    )
    cfg = a["config"]
    require(
        [
            cfg[k]
            for k in (
                "cycles",
                "grad_cycles",
                "hidden_size",
                "explore_k",
                "noisy_solution_init",
                "late_nearest_ce_steps",
                "halt_exploration_prob",
                "convergence_threshold",
            )
        ]
        == [4, 2, 32, 2, False, 0, 0.0, 0.25],
        "wrong compact settings",
    )
    batches = {}
    for method, path in paths.items():
        x = np.load(path / "batches.npy", allow_pickle=False)
        require(
            x.shape == (960, 48) and x.dtype == np.int32 and 0 <= x.min() and x.max() < len(data["train"]),
            "bad batch",
        )
        require(sha256(x.tobytes()).hexdigest() == meta[method]["batches_sha256"], "indices checksum")
        require(len(np.unique(x)) == meta[method]["unique_seen"], "unique draws")
        batches[method] = x
    np.testing.assert_array_equal(batches["base"], batches["carry"])
    with np.load(paths["carry"] / "trace.npz", allow_pickle=False) as trace:
        active, steps, halted = (trace[name] for name in ("active", "segment", "halted"))
    fresh = verify_schedule(batches["base"], active, steps, halted, batches["reset"])
    require(
        a["active_sha256"] == b["batches_sha256"] and a["active_unique"] == b["unique_seen"],
        "replay mismatch",
    )
    continued = int((~fresh).sum())
    early = int((halted & (steps < 4)).sum())
    counts = np.bincount(steps.ravel(), minlength=5)[1:].tolist()
    require(
        counts == a["segment_counts"]
        and continued == a["verified_transfers"]
        and b["verified_transfers"] == 0,
        "missing segment checks",
    )
    require(early == a["early_halts"] and int((~halted[-1]).sum()) == a["unfinished"], "missing halt events")
    unique = np.unique(active)
    return {
        "graphs": len(data["train"]),
        "active_graphs": len(unique),
        "base_graphs": meta["base"]["unique_seen"],
        "total_rows": steps.size,
        "starts": int(fresh.sum()),
        "transfers": continued,
        "transfer_pct": 100 * continued / steps.size,
        "segment_1": counts[0],
        "segment_2": counts[1],
        "segment_3": counts[2],
        "segment_4": counts[3],
        "early_halts": early,
        "unfinished": a["unfinished"],
        "completed": int(halted.sum()),
        "mean_segments_completed": float(steps[halted].mean()),
        "proposed_identical": True,
        "replayed_identical": True,
        "active_seen_test": int(np.isin(data["test_group"], data["train_group"][unique]).sum()),
        "base_seen_test": int(np.isin(data["test_group"], data["train_group"]).sum()),
        "base_seconds": meta["base"]["seconds"],
        "carry_seconds": a["seconds"],
        "reset_seconds": b["seconds"],
    }


def inspect_predictions(ref, out, paths, data, meta, p, n, seed, *, checkpoint_hashes=None):
    graph = data["test"]
    pred = {}
    for m in METHODS:
        path = out / "predictions" / f"{p}_{n}" / f"{m}_{seed}.npz"
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["depths"], DEPTHS)
            require(saved["test_sha256"].item() == sha256(graph.tobytes()).hexdigest(), "test order")
            for k in ("final", "dev"):
                weights = paths[m] / f"{k}.pt"
                # The public archive carries independently recorded file hashes. Local
                # training runs always check the actual checkpoint bytes by default.
                digest = (sha256(weights.read_bytes()).hexdigest() if checkpoint_hashes is None
                          else checkpoint_hashes[weights])
                require(digest == saved[k + "_sha256"].item(), "predictions refer to different weights")
                pred[m, k] = saved[k]
                require(pred[m, k].shape == (len(DEPTHS), len(graph), n), "prediction shape")
                if m == "base":
                    with np.load(ref / f"predictions_{p}_{n}.npz", allow_pickle=False) as prior:
                        np.testing.assert_array_equal(pred[m, k][0], prior[f"ebr_{seed}_{k}"])
    for kind in ("final", "dev"):
        for i, depth in enumerate(DEPTHS):
            row = {"checkpoint": kind, "steps": depth, "test": len(graph)}
            solved = {}
            for m in METHODS:
                ok, conflicts = grade(graph, pred[m, kind][i])
                solved[m] = ok
                row[m + "_step"] = meta[m]["updates" if kind == "final" else "dev_step"]
                row[m + "_solved"] = int(ok.sum())
                row[m + "_pct"] = 100 * float(ok.mean())
                row[m + "_conflicts"] = conflicts
            for x, y in CONTRASTS:
                name = f"{x}_minus_{y}"
                row[name + "_pp"] = row[x + "_pct"] - row[y + "_pct"]
                row[name + "_gained"] = int((solved[x] & ~solved[y]).sum())
                row[name + "_lost"] = int((~solved[x] & solved[y]).sum())
            yield row


def summarize(rows, pieces):
    """First average the three fits of a split. Weight all split means equally."""
    keys = [m + "_pct" for m in METHODS] + [f"{x}_minus_{y}_pp" for x, y in CONTRASTS]
    result = []
    for group, panels in pieces.items():
        for n in SIZES:
            for k in ("final", "dev"):
                for d in DEPTHS:
                    chosen = [
                        r
                        for r in rows
                        if r["regime"] in panels
                        and r["vertices"] == n
                        and r["checkpoint"] == k
                        and r["steps"] == d
                    ]
                    if not chosen:
                        continue
                    require(len(chosen) == len(panels) * len(SEEDS), "incomplete group")
                    out = {
                        "series": group,
                        "vertices": n,
                        "checkpoint": k,
                        "steps": d,
                        "trainings_per_method": len(chosen),
                        "splits": len(panels),
                        "graphs": chosen[0]["test"],
                        "answers_per_method": sum(r["test"] for r in chosen),
                    }
                    for key in keys:
                        values = np.array([[r[key] for r in chosen if r["regime"] == p] for p in panels])
                        means = values.mean(axis=1)
                        out[key] = float(means.mean())
                        out[key + "_sd_seeds"] = float(np.sqrt(values.var(axis=1, ddof=1).mean()))
                        out[key + "_sd_splits"] = float(means.std(ddof=1)) if len(means) > 1 else ""
                        if "minus" in key:
                            label = key.removesuffix("_pp")
                            out[label + "_positive_pairs"] = int((values > 0).sum())
                            out[label + "_tied_pairs"] = int((values == 0).sum())
                            out[label + "_negative_pairs"] = int((values < 0).sum())
                            out[label + "_positive_splits"] = int((means > 1e-10).sum())
                            out[label + "_negative_splits"] = int((means < -1e-10).sum())
                            for z in ("gained", "lost"):
                                out[label + "_" + z] = sum(r[label + "_" + z] for r in chosen)
                        else:
                            m = key.removesuffix("_pct")
                            out[m + "_solved"] = sum(r[m + "_solved"] for r in chosen)
                            out[m + "_conflicts"] = sum(r[m + "_conflicts"] for r in chosen)
                    require(
                        abs(
                            out["carry_minus_base_pp"]
                            - out["carry_minus_reset_pp"]
                            - out["reset_minus_base_pp"]
                        )
                        < 1e-8,
                        "contrast decomposition",
                    )
                    result.append(out)
    return result


def verify(ref, out, *, checkpoint_hashes=None):
    records, checks = [], []
    for n, (size, digest) in TEST.items():
        source = ref / "data" / f"gc{n}_test.npy"
        require(sha256(source.read_bytes()).hexdigest() == digest, "bad test data")
        test = np.load(source, allow_pickle=False)
        require(len(test) == size, "test graph count")
        for group, panels in GROUPS.items():
            for p in panels:
                with np.load(ref / "data" / f"{p}_{n}.npz", allow_pickle=False) as raw:
                    data = dict(raw)
                np.testing.assert_array_equal(test, data["test"])
                expected = {8: 1853, 10: 1388} if group == "standard" else {8: 98, 10: 319}
                require(len(data["train"]) == expected[n], "training size")
                if group in ("strict", "pilot_strict"):
                    sets = [set(data[s + "_group"]) for s in ("train", "dev", "test")]
                    require(len(set.union(*sets)) == sum(map(len, sets)), "shared structures")
                for seed in SEEDS:
                    paths = {
                        key: root / "runs" / f"{p}_{n}" / f"ebr_{seed}"
                        for key, root in (("base", ref), ("reset", out / "reset"), ("carry", out))
                    }
                    meta = {m: json.loads((f / "train.json").read_text()) for m, f in paths.items()}
                    info = {"series": group, "regime": p, "vertices": n, "seed": seed}
                    checks.append({**info, **inspect_run(meta, paths, data, p, n, seed)})
                    predictions = inspect_predictions(
                        ref, out, paths, data, meta, p, n, seed, checkpoint_hashes=checkpoint_hashes
                    )
                    records.extend({**info, **r} for r in predictions)
    summary = summarize(records, GROUPS)
    panels = summarize(records, {p: [p] for g in GROUPS.values() for p in g})
    require(
        (len(checks), len(records), len(summary), len(panels)) == (78, 624, 80, 208),
        "unexpected result count",
    )
    write_csv(out / "transfer_audit.csv", checks)
    write_csv(out / "scores.csv", records)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "per_split.csv", panels)
    print(
        f"PASS: {len(checks)} matched triplets, {sum(c['total_rows'] for c in checks):,} aligned rows, "
        f"{sum(c['transfers'] for c in checks):,} transfers"
    )
    for r in summary:
        if r["checkpoint"] == "final" and r["steps"] in (4, 16):
            print(r["series"], r["vertices"], r["steps"], *(f"{r[m + '_pct']:.2f}" for m in METHODS))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    verify(a.reference, a.out)
