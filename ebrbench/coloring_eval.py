"""Audit training and grade frozen checkpoints on one prediction per GRAM test graph."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from .coloring_data import (REGIMES, REPEATS, SAMPLE_IDS, STRICT, STRICT_IDS, grade,
                            load_source, matched_panel, strict_holdout)
from .coloring_train import CYCLES, DEV_SEED, MODELS, SEEDS, SIZES, TEST_SEED, UPDATES, inputs, state_digest
from .models import Recipe, build
from .runner import predict


def write_rows(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def compare_series(records):
    """Compare final checkpoints in percentage points before rounding any rates."""
    rates = {(r["vertices"], r["model"], r["regime"], r["seed"]): 100 * r["solved"] / r["total"]
             for r in records if r["checkpoint"] == "final"}
    for n in SIZES:
        for model in MODELS:
            scores = {regime: np.array([rates[n, model, regime, seed] for seed in SEEDS])
                      for regime in REGIMES}
            control = scores["matched"]
            gap = control - scores["disjoint"]
            yield dict(vertices=n, model=model,
                       **{f"{r}_pct": round(float(values.mean()), 3) for r, values in scores.items()},
                       matched_minus_standard_pp=round(float((control - scores["standard"]).mean()), 3),
                       matched_minus_disjoint_pp=round(float(gap.mean()), 3),
                       **{f"matched_minus_disjoint_pp_seed_{s}": round(float(d), 3)
                          for s, d in zip(SEEDS, gap, strict=True)})


def subset_stats(folder, draws=REPEATS):
    """Record composition and pairwise overlaps without using them for sampling."""
    for n in SIZES:
        rows = {}
        for name in draws:
            with np.load(folder / f"{name}_{n}.npz", allow_pickle=False) as data:
                rows[name] = frozenset(data["train_rows"])
        if len(set(rows.values())) != len(draws):
            raise ValueError(f"Duplicated subset for size {n}")
        for name in draws:
            with np.load(folder / f"{name}_{n}.npz", allow_pickle=False) as data:
                extra = {}
                if name in STRICT_IDS:
                    extra = dict(dev_structures=len(np.unique(data["dev_group"])),
                                 common_to_all=len(frozenset.intersection(*rows.values())),
                                 proposals=int(data["attempts"]))
                yield dict(vertices=n, regime=name, train=len(rows[name]),
                           train_structures=len(np.unique(data["train_group"])),
                           dev=len(data["dev"]), test=len(data["test"]),
                           test_seen=int(np.isin(data["test_group"], data["train_group"]).sum()),
                           union_size=len(frozenset.union(*rows.values())),
                           **extra, **{f"overlap_{other}": len(rows[name] & rows[other]) for other in draws})


def summarize_draws(records, draws=REPEATS):
    """The five new draws are the units of comparison. The first pilot stays separate."""
    counts = {(r["checkpoint"], r["vertices"], r["model"], r["regime"], r["seed"]):
              (r["solved"], r["total"]) for r in records}
    if len(counts) != len(records):
        raise ValueError("Duplicate run in the repeated-draw results")
    regimes = {row["regime"] for row in records}
    for kind in ("final", "dev"):
        for n in SIZES:
            for model in MODELS:
                entries = {name: np.array([counts[kind, n, model, name, s] for s in SEEDS])
                           for name in regimes}
                totals = np.concatenate([a[:, 1] for a in entries.values()])
                if totals.min() <= 0 or totals.min() != totals.max():
                    raise ValueError("Mismatched test denominators")
                scale = 100.0 / totals[0]
                solved = np.stack([entries[name][:, 0] for name in draws])
                summed = solved.sum(axis=1)
                means = scale * summed / len(SEEDS)
                row = dict(vertices=n, model=model, checkpoint=kind, test_graphs=int(totals[0]),
                           draws=len(draws), seeds_per_draw=len(SEEDS), fits=solved.size,
                           mean_pct=means.mean(), draw_sd_pp=means.std(ddof=1),
                           within_draw_sd_pp=scale * np.sqrt(solved.var(axis=1, ddof=1).mean()),
                           min_draw_pct=means.min(), max_draw_pct=means.max(),
                           **{f"{name}_pct": x for name, x in zip(draws, means, strict=True)})
                strict = draws == STRICT
                references = ("standard",) if strict else ("standard", "disjoint")
                for name in references:
                    if name in regimes:
                        reference = entries[name][:, 0].sum()
                        row[f"{name}_pct"] = scale * reference / len(SEEDS)
                        row[f"minus_{name}_pp"] = means.mean() - row[f"{name}_pct"]
                        if name == "disjoint":
                            row["above_disjoint"] = int((summed > reference).sum())
                            row["equal_disjoint"] = int((summed == reference).sum())
                            row["below_disjoint"] = int((summed < reference).sum())
                pilot = "disjoint" if strict else "matched"
                if pilot in regimes:
                    row["pilot_pct"] = scale * entries[pilot][:, 0].mean()
                    row["with_pilot_mean_pct"] = (means.sum() + row["pilot_pct"]) / (len(draws) + 1)
                if strict and set(REPEATS).issubset(regimes):
                    random = np.stack([entries[r][:, 0] for r in REPEATS])
                    random_means = scale * random.mean(axis=1)
                    row.update(random_mean_pct=random_means.mean(),
                               random_sd_pp=random_means.std(ddof=1),
                               random_within_draw_sd_pp=scale * np.sqrt(random.var(axis=1, ddof=1).mean()),
                               random_minus_disjoint_pp=random_means.mean() - means.mean())
                yield {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
                       for k, v in row.items()}


def audit(root, regime, n, data):
    """Compare actual row IDs across architectures, including order and repetitions."""
    digest = hashlib.sha256(data["train"].tobytes() + data["y"].tobytes()).hexdigest()
    np.testing.assert_array_equal(data["test"], load_source(root / "data", n, "test"))
    for key in ("train", "y"):
        expected = load_source(root / "data", n, key)[data["train_rows"]]
        np.testing.assert_array_equal(data[key], expected)
    if regime in SAMPLE_IDS:
        with np.load(root / "data" / f"standard_{n}.npz", allow_pickle=False) as standard, \
             np.load(root / "data" / f"disjoint_{n}.npz", allow_pickle=False) as disjoint:
            expected = matched_panel(standard, n, len(disjoint["train"]), SAMPLE_IDS[regime])
            for key, array in expected.items():
                np.testing.assert_array_equal(data[key], array)
        if len(np.unique(data["train_rows"])) != len(data["train"]):
            raise ValueError("Duplicate training rows in the random subset")
    if regime in STRICT_IDS:
        with np.load(root / "data" / f"disjoint_{n}.npz", allow_pickle=False) as prior:
            ids = np.concatenate([prior["train_group"], prior["dev_group"]])
            rows = np.concatenate([prior["train_rows"], prior["dev_rows"]])
            held, attempts = strict_holdout(ids, n, STRICT_IDS[regime],
                                            len(np.unique(prior["dev_group"])), len(prior["dev"]))
            dev = np.isin(ids, held)
            for part, mask in (("train", ~dev), ("dev", dev)):
                np.testing.assert_array_equal(np.sort(data[part + "_rows"]), np.sort(rows[mask]))
            np.testing.assert_array_equal(data["dev"], load_source(root / "data", n, "train")[data["dev_rows"]])
            if int(data["attempts"]) != attempts:
                raise ValueError("Different proposal count when replaying the strict split")
    if regime == "disjoint" or regime in STRICT_IDS:
        groups = [set(data[f"{k}_group"]) for k in ("train", "dev", "test")]
        if sum(map(len, groups)) != len(set.union(*groups)):
            raise ValueError("Isomorphic inputs across splits")
    runs = root / "runs" / f"{regime}_{n}"
    for seed in SEEDS:
        reference = None
        for name in MODELS:
            path = runs / f"{name}_{seed}"
            meta = json.loads((path / "train.json").read_text())
            batch = np.load(path / "batches.npy", allow_pickle=False)
            if (meta["model"], meta["vertices"], meta["seed"], meta["regime"]) != (name, n, seed, regime):
                raise ValueError(f"Incorrect metadata in {path}")
            if batch.shape != (UPDATES, 48) or batch.min() < 0 or batch.max() >= len(data["train"]):
                raise ValueError(f"Bad training indices in {path}")
            if meta["training_sha256"] != digest or meta["batches_sha256"] != hashlib.sha256(batch.tobytes()).hexdigest():
                raise ValueError(f"Training record mismatch in {path}")
            if regime != "standard" and regime != "disjoint" and (root / "runs" / f"disjoint_{n}").exists():
                paired = root / "runs" / f"disjoint_{n}" / path.name
                prior = json.loads((paired / "train.json").read_text())
                for key in ("initial_sha256", "train_graphs", "updates", "batch", "cycles", "parameters"):
                    if meta[key] != prior[key]:
                        raise ValueError(f"Different {key} in paired runs for {path}")
                np.testing.assert_array_equal(batch, np.load(paired / "batches.npy", allow_pickle=False))
            if reference is not None:
                np.testing.assert_array_equal(reference, batch)
            reference = batch


def evaluate(root):
    torch.set_num_threads(1)
    records, summary = [], []
    regimes = [r for r in (*REGIMES, *REPEATS, *STRICT)
               if any((root / "runs" / f"{r}_{n}").exists() for n in SIZES)]
    if not regimes:
        raise ValueError(f"No training runs in {root}")
    for regime in regimes:
        for n in SIZES:
            panel = f"{regime}_{n}"
            with np.load(root / "data" / f"{panel}.npz", allow_pickle=False) as f:
                data = dict(f)
            audit(root, regime, n, data)
            adj = data["test"]
            test, dev = inputs(adj, "test"), inputs(data["dev"], "dev")
            saved = {}
            for name in MODELS:
                for seed in SEEDS:
                    folder = root / "runs" / panel / f"{name}_{seed}"
                    meta = json.loads((folder / "train.json").read_text())
                    torch.manual_seed(seed)
                    model = build(Recipe(f"gc{n}", name, "compact"))
                    if state_digest(model) != meta["initial_sha256"]:
                        raise ValueError(f"Cannot reproduce random initialization for {folder}")
                    for kind in ("final", "dev"):
                        state = torch.load(folder / f"{kind}.pt", weights_only=True, map_location="cpu")
                        model.load_state_dict(state, strict=True)
                        if kind == "final" and state_digest(model) != meta["final_sha256"]:
                            raise ValueError(f"Checkpoint mismatch for {folder}")
                        step = meta["updates"] if kind == "final" else meta["dev_step"]
                        expected = next(r for r in meta["history"] if r["step"] == step)
                        val = predict(model, dev, DEV_SEED, CYCLES).bits
                        valid, errors = grade(data["dev"], val)
                        if (int(valid.sum()), int(errors.sum())) != (expected["solved"], expected["conflicts"]):
                            raise ValueError(f"Validation replay mismatch for {folder}/{kind}")
                        pred = predict(model, test, TEST_SEED, CYCLES).bits
                        saved[f"{name}_{seed}_{kind}"] = pred
                        ok, conflicts = grade(adj, pred)
                        records.append(dict(regime=regime, vertices=n, model=name, seed=seed,
                                            checkpoint=kind, step=step, parameters=meta["parameters"],
                                            solved=int(ok.sum()), total=len(adj),
                                            solved_pct=round(100*float(ok.mean()), 4),
                                            conflicting_edges=int(conflicts.sum())))
            dsatur = []
            for a in adj:
                colors = nx.coloring.greedy_color(nx.from_numpy_array(a), strategy="DSATUR")
                dsatur.append([colors[v] for v in range(n)])
            saved["dsatur"] = np.asarray(dsatur, dtype=np.int16)
            np.savez_compressed(root / f"predictions_{panel}.npz", **saved)
            for kind in ("final", "dev"):
                for name in (*MODELS, "dsatur"):
                    samples = ([saved["dsatur"]] if name == "dsatur" else
                               [saved[f"{name}_{s}_{kind}"] for s in SEEDS])
                    grades = [grade(adj, y) for y in samples]
                    counts = np.asarray([ok.sum() for ok, _ in grades])
                    rates = 100 * counts / len(adj)
                    row = dict(regime=regime, vertices=n, model=name, checkpoint=kind,
                               graphs=len(adj), runs=len(samples), solved=" ".join(map(str, counts)),
                               mean_pct=round(float(rates.mean()), 3),
                               sd_pct=round(float(rates.std(ddof=1)), 3) if len(samples) > 1 else "",
                               mean_conflicts=round(float(np.mean([cl.sum() for _, cl in grades])), 3))
                    summary.append(row)
                    if kind == "final":
                        print(panel, name, row["solved"], row["mean_pct"], flush=True)
    write_rows(root / "scores.csv", records)
    write_rows(root / "summary.csv", summary)
    if set(REGIMES).issubset(regimes):
        write_rows(root / "comparisons.csv", list(compare_series(records)))
    if set(REPEATS).issubset(regimes):
        write_rows(root / "repeat_summary.csv", list(summarize_draws(records)))
        write_rows(root / "subsets.csv", list(subset_stats(root / "data")))
    if set(STRICT).issubset(regimes):
        write_rows(root / "disjoint_summary.csv", list(summarize_draws(records, STRICT)))
        write_rows(root / "disjoint_splits.csv", list(subset_stats(root / "data", STRICT)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    evaluate(parser.parse_args().out)
