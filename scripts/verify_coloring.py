"""Regrade saved GRAM outputs offline with just NumPy, without launching the models."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

REPEATS = ("draw1", "draw2", "draw3", "draw4", "draw5")
STRICT = ("strict1", "strict2", "strict3", "strict4", "strict5")


def count(graphs, colors):
    if colors.shape != graphs.shape[:2] or not np.issubdtype(colors.dtype, np.integer):
        raise ValueError("Bad prediction dimensions or dtype")
    solved, conflicts = 0, 0
    for a, y in zip(graphs, colors):
        bad = sum(int(y[i] == y[j]) for i, j in zip(*np.nonzero(np.triu(a, 1))))
        solved += int(set(y) <= {0, 1, 2} and not bad)
        conflicts += bad
    return solved, conflicts


def check_sample(folder, n, data, split):
    """Replay the draw independently of the training code and check intact holdouts."""
    size = {8: 98, 10: 319}[n]
    with np.load(folder / f"standard_{n}.npz", allow_pickle=False) as standard, \
         np.load(folder / f"disjoint_{n}.npz", allow_pickle=False) as strict:
        idx = data["standard_indices"]
        if (len(strict["train"]) != size or len(np.unique(idx)) != size
                or int(data["sample_seed"]) != 20261219):
            raise ValueError(f"Bad sample for {n} vertices")
        entropy = [20261219, n]
        if split in REPEATS:
            draw = REPEATS.index(split) + 1
            if int(data["draw"]) != draw:
                raise ValueError(f"Incorrect draw ID for {split}")
            entropy.append(draw)
        drawn = np.random.default_rng(entropy).choice(len(standard["train"]), size, replace=False)
        np.testing.assert_array_equal(idx, drawn)
        for key in ("train", "train_rows", "y", "train_group"):
            np.testing.assert_array_equal(data[key], standard[key][idx])
        for key in ("dev", "dev_rows", "dev_group", "test", "test_group"):
            np.testing.assert_array_equal(data[key], standard[key])
        if split in REPEATS:
            manifest = np.loadtxt(folder / f"{split}_rows_{n}.csv", delimiter=",", skiprows=1, dtype=int)
            expected = np.column_stack((np.arange(size), idx, data["train_rows"], data["train_group"]))
            np.testing.assert_array_equal(manifest, expected)


def check_strict(folder, n, data, name, raw):
    """Reconstruct the first admissible class draw from the original disjoint pool."""
    train_size, dev_size, k = {8: (98, 5, 4), 10: (319, 14, 12)}[n]
    with np.load(folder / f"disjoint_{n}.npz", allow_pickle=False) as base:
        rows = np.concatenate((base["train_rows"], base["dev_rows"]))
        groups = np.concatenate((base["train_group"], base["dev_group"]))
        np.testing.assert_array_equal(data["test_group"], base["test_group"])
    draw = STRICT.index(name) + 1
    if (int(data["draw"]), int(data["split_seed"])) != (draw, 20261106):
        raise ValueError(f"Incorrect draw metadata for {name}/{n}")
    rng = np.random.default_rng([20261106, n, draw])
    classes = np.unique(groups)
    for i in range(1, 100001):
        held = rng.permutation(classes)[:k]
        dev = np.isin(groups, held)
        if int(dev.sum()) == dev_size:
            break
    else:
        raise ValueError("No matching validation groups")
    if int(data["attempts"]) != i or (~dev).sum() != train_size:
        raise ValueError(f"Wrong split size or proposal count for {name}/{n}")
    for part, mask in (("train", ~dev), ("dev", dev)):
        # Training and validation retain the original lexicographic graph order.
        ids = rows[mask]
        _, order = np.unique(raw[ids], axis=0, return_index=True)
        np.testing.assert_array_equal(data[f"{part}_rows"], ids[order])
        np.testing.assert_array_equal(data[part], raw[ids[order]])
        np.testing.assert_array_equal(data[f"{part}_group"], groups[mask][order])
        table = np.loadtxt(folder / f"{name}_{part}_rows_{n}.csv", delimiter=",", skiprows=1, dtype=int)
        np.testing.assert_array_equal(table, np.column_stack((np.arange(len(ids)), ids[order], groups[mask][order])))


def check_structures(folder, n):
    """Audit the shared eligible pool and test classes independently of preparation."""
    import networkx as nx

    buckets = defaultdict(list)
    degrees = {}
    with np.load(folder / f"disjoint_{n}.npz", allow_pickle=False) as base:
        for part in ("train", "dev", "test"):
            for adj, group in zip(base[part], base[part + "_group"], strict=True):
                key = tuple(sorted(adj.sum(axis=0).tolist()))
                if degrees.setdefault(group, key) != key:
                    raise ValueError(f"Inconsistent degrees for class {group}")
                buckets[key].append((nx.from_numpy_array(adj), group))
    pairs = 0
    for bucket in buckets.values():
        for (u, a), (v, b) in combinations(bucket, 2):
            if nx.vf2pp_is_isomorphic(u, v) != (a == b):
                raise ValueError(f"Incorrect class membership for {a}, {b} at n={n}")
            pairs += 1
    print(f"PASS: n={n}, {len(degrees)} structure classes, {pairs} VF2++ comparisons.")


def verify_repeats(root, rows, splits, draws=REPEATS):
    """Recalculate means from integer scores, with one observation per subset."""
    strict = draws == STRICT
    split_file = "disjoint_splits.csv" if strict else "subsets.csv"
    report_file = "disjoint_summary.csv" if strict else "repeat_summary.csv"
    with (root / split_file).open(newline="") as stream:
        subsets = list(csv.DictReader(stream))
    if len(subsets) != 10 or {(s["vertices"], s["regime"]) for s in subsets} != set(product(("8", "10"), draws)):
        raise ValueError("Expected five subset descriptions per size")
    for n in ("8", "10"):
        ids = {}
        for s in (row for row in subsets if row["vertices"] == n):
            name = s["regime"]
            with np.load(root / "data" / f"{name}_{n}.npz", allow_pickle=False) as panel:
                ids[name] = frozenset(panel["train_rows"])
                groups = set(panel["train_group"])
                seen = sum(g in groups for g in panel["test_group"])
                actual = (len(ids[name]), len(groups), len(panel["dev"]), len(panel["test"]), seen)
                if actual != tuple(int(s[k]) for k in ("train", "train_structures", "dev", "test", "test_seen")):
                    raise ValueError(f"Incorrect subset statistics for {name}/{n}")
                if strict and (int(s["dev_structures"]) != len(set(panel["dev_group"])) or
                               int(s["proposals"]) != int(panel["attempts"])):
                    raise ValueError(f"Incorrect validation metadata for {name}/{n}")
        if len(set(ids.values())) != 5:
            raise ValueError("Duplicate training subsets")
        for s in (row for row in subsets if row["vertices"] == n):
            if len(frozenset.union(*ids.values())) != int(s["union_size"]):
                raise ValueError("Incorrect number of distinct training graphs")
            if strict and len(frozenset.intersection(*ids.values())) != int(s["common_to_all"]):
                raise ValueError("Incorrect number of training graphs shared across all splits")
            for other in draws:
                if len(ids[s["regime"]] & ids[other]) != int(s[f"overlap_{other}"]):
                    raise ValueError("Incorrect overlap between subsets")
    with (root / report_file).open(newline="") as stream:
        report = list(csv.DictReader(stream))
    expected = set(product(("8", "10"), ("ebr", "trm", "strm"), ("final", "dev")))
    if len(report) != len(expected) or {(r["vertices"], r["model"], r["checkpoint"]) for r in report} != expected:
        raise ValueError("Missing or repeated summary for a model, size or checkpoint")
    for row in report:
        matching = [r for r in rows if all(r[k] == row[k] for k in ("vertices", "model", "checkpoint"))]
        totals = {int(r["total"]) for r in matching}
        if totals != {int(row["test_graphs"])} or [int(row[k]) for k in ("draws", "seeds_per_draw", "fits")] != [5, 3, 15]:
            raise ValueError("Incorrect counts in the repeat summary")
        pct = 100 / int(row["test_graphs"])
        solved = {s: [int(r["solved"]) for r in matching if r["regime"] == s] for s in splits}
        sums = {s: sum(v) for s, v in solved.items()}
        means = [pct * sums[s] / 3 for s in draws]
        within = sum((x - sums[s] / 3) ** 2 for s in draws for x in solved[s])
        checks = dict(mean_pct=statistics.mean(means), draw_sd_pp=statistics.stdev(means),
                      within_draw_sd_pp=pct * math.sqrt(within / 10),
                      min_draw_pct=min(means), max_draw_pct=max(means))
        checks.update({f"{s}_pct": mean for s, mean in zip(draws, means)})
        pilot = "disjoint" if strict else "matched"
        if pilot in splits:
            checks["pilot_pct"] = pct * sums[pilot] / 3
            checks["with_pilot_mean_pct"] = statistics.mean(means + [checks["pilot_pct"]])
        references = ("standard",) if strict else ("standard", "disjoint")
        for s in references:
            if s in splits:
                checks[f"{s}_pct"] = pct * sums[s] / 3
                checks[f"minus_{s}_pp"] = checks["mean_pct"] - checks[f"{s}_pct"]
        if strict and set(REPEATS).issubset(splits):
            random_means = [pct * sums[s] / 3 for s in REPEATS]
            variance = statistics.mean(statistics.variance(solved[s]) for s in REPEATS)
            checks.update(random_mean_pct=statistics.mean(random_means),
                          random_sd_pp=statistics.stdev(random_means),
                          random_within_draw_sd_pp=pct * math.sqrt(variance),
                          random_minus_disjoint_pp=statistics.mean(random_means) - checks["mean_pct"])
        if not strict and "disjoint" in splits:
            gaps = [sums[s] - sums["disjoint"] for s in REPEATS]
            checks.update(above_disjoint=sum(v > 0 for v in gaps),
                          equal_disjoint=gaps.count(0), below_disjoint=sum(v < 0 for v in gaps))
        for field, value in checks.items():
            if not math.isclose(value, float(row[field]), abs_tol=.000051):
                raise ValueError(f"Incorrect {field} in the repeat summary")
    print(f"PASS: fixed-budget and validation-selected summaries in {report_file}.")


def verify(root, verify_structures=False):
    with (root / "scores.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (root / "summary.csv").open(newline="") as stream:
        aggregate = list(csv.DictReader(stream))
    splits = [s for s in ("standard", "matched", "disjoint", *REPEATS, *STRICT)
              if any((root / "runs" / f"{s}_{n}").exists() for n in (8, 10))]
    keys = ("regime", "vertices", "model", "checkpoint")
    models, kinds = ("ebr", "trm", "strm"), ("final", "dev")
    for table, fields, names, extra in (
        (rows, (*keys, "seed"), models, [("11", "29", "53")]),
        (aggregate, keys, (*models, "dsatur"), []),
    ):
        expected = set(product(splits, ("8", "10"), names, kinds, *extra))
        actual = {tuple(r[k] for k in fields) for r in table}
        if not expected or actual != expected or len(table) != len(expected):
            raise ValueError("Incomplete or duplicated run set")
    checked = 0
    for n in (8, 10):
        if verify_structures:
            check_structures(root / "data", n)
        test = np.load(root / "data" / f"gc{n}_test.npy", allow_pickle=False)
        paired = {}
        raw = {k: np.load(root / "data" / f"gc{n}_{k}.npy", allow_pickle=False) for k in ("train", "y")}
        for split in splits:
            tag = f"{split}_{n}"
            with np.load(root / "data" / f"{tag}.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(test, data["test"])
                for key in ("train", "y"):
                    np.testing.assert_array_equal(data[key], raw[key][data["train_rows"]])
                if count(data["train"], data["y"]) != (len(data["train"]), 0):
                    raise ValueError("Invalid training labels")
                digest = hashlib.sha256(data["train"].tobytes() + data["y"].tobytes()).hexdigest()
                size, dev_size = len(data["train"]), len(data["dev"])
                if split in ("matched", *REPEATS):
                    check_sample(root / "data", n, data, split)
                if split in STRICT:
                    check_strict(root / "data", n, data, split, raw["train"])
                if split == "disjoint" or split in STRICT:
                    sets = [set(data[f"{k}_group"]) for k in ("train", "dev", "test")]
                    if sum(map(len, sets)) != len(set.union(*sets)):
                        raise ValueError("Overlapping structure groups")
            batches = {}
            with np.load(root / f"predictions_{tag}.npz", allow_pickle=False) as preds:
                for r in rows:
                    if r["regime"] != split or int(r["vertices"]) != n:
                        continue
                    model, seed, kind = r["model"], r["seed"], r["checkpoint"]
                    folder = root / "runs" / tag / f"{model}_{seed}"
                    metadata = json.loads((folder / "train.json").read_text())
                    batch = np.load(folder / "batches.npy", allow_pickle=False)
                    if (metadata["model"], metadata["seed"], metadata["vertices"], metadata["regime"]) != (
                            model, int(seed), n, split):
                        raise ValueError(f"Incorrect fit identifiers in {folder}")
                    if (metadata["updates"], metadata["batch"], metadata["cycles"], metadata["dev_graphs"]) != (
                            960, 48, 4, dev_size):
                        raise ValueError(f"Incorrect training budget or validation size in {folder}")
                    if int(r["step"]) != (960 if kind == "final" else metadata["dev_step"]):
                        raise ValueError(f"Incorrect checkpoint step for {folder}")
                    if (batch.shape != (960, 48) or metadata["initial_sha256"] == metadata["final_sha256"]
                            or metadata["training_sha256"] != digest or metadata["train_graphs"] != size
                            or metadata["batches_sha256"] != hashlib.sha256(batch.tobytes()).hexdigest()
                            or not np.array_equal(np.unique(batch), np.arange(size))):
                        raise ValueError(f"Bad training log in {folder}")
                    if split != "standard":
                        pair = (metadata["initial_sha256"], metadata["batches_sha256"], metadata["train_graphs"])
                        if paired.setdefault((model, seed), pair) != pair:
                            raise ValueError(f"Unpaired initialization or batches for {folder}")
                    np.testing.assert_array_equal(batches.setdefault(seed, batch), batch)
                    solved, clashes = count(test, preds[f"{model}_{seed}_{kind}"])
                    if (solved, clashes, len(test)) != tuple(int(r[k]) for k in ("solved", "conflicting_edges", "total")):
                        raise ValueError(f"Wrong test score for {folder}")
                    checked += 1
                for row in aggregate:
                    if row["regime"] != split or int(row["vertices"]) != n:
                        continue
                    name, kind = row["model"], row["checkpoint"]
                    keys = ["dsatur"] if name == "dsatur" else [f"{name}_{s}_{kind}" for s in (11, 29, 53)]
                    totals = [count(test, preds[key]) for key in keys]
                    counts = [v for v, _ in totals]
                    if counts != list(map(int, row["solved"].split())):
                        raise ValueError(f"Bad per-seed totals for {tag}/{name}/{kind}")
                    if abs(100*np.mean(counts)/len(test) - float(row["mean_pct"])) > .00051:
                        raise ValueError("Bad mean percentage")
    if set(REPEATS).issubset(splits):
        verify_repeats(root, rows, splits)
    if set(STRICT).issubset(splits):
        verify_repeats(root, rows, splits, STRICT)
    print(f"PASS: {checked} checkpoint scores, {len(aggregate)} summaries, "
          f"{len(splits) * 6} paired sets of three training runs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-structures", action="store_true",
                        help="Also recheck exact graph isomorphism in the disjoint pool using NetworkX.")
    args = parser.parse_args()
    verify(args.out, args.check_structures)
