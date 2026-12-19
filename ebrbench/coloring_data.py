"""Reproduce the two fixed GRAM panels. Only training data include target colors."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import networkx as nx
import numpy as np

SOURCE = "https://huggingface.co/datasets/CUN-bjy/graph-coloring/resolve/08d5f1f8791a532cfb48fac88660e285fc72d857"
FILES = {"train": "train_adjacencies", "y": "train_colorings", "test": "test_adjacencies"}
DIGESTS = {
    8: {"train": "470e8e00b59f471ae8596241811d05c5064c83669b432e38805b4416ecfe1a16",
        "y": "3e20eea2e97d44bd71457cc7b20321d45c5aa26946887616d12079f906429748",
        "test": "e04461d25ee508bd228b335114a2a507c3e77dfc354273c54fd2d83706736681"},
    10: {"train": "dd3e63ada1de8c342b13289ac7ba56b97b4f7c20a6e4f72cdadc102458411f62",
         "y": "7444a8e937fcc854eb306779bdc69326b4938f728d70491d8e1fa9fcf4566a03",
         "test": "97815d8cf86ef714b0a8aae8c4e055e3cbd80cc1dce7096d25dce143da441b9c"},
}
SPLIT_SEED = 20261106
SAMPLE_SEED = 20261219
REGIMES = ("standard", "matched", "disjoint")
REPEATS = tuple(f"draw{i}" for i in range(1, 6))
STRICT = tuple(f"strict{i}" for i in range(1, 6))
SAMPLE_IDS = {name: i for i, name in enumerate(("matched", *REPEATS))}
STRICT_IDS = {name: i for i, name in enumerate(STRICT, 1)}


def load_source(folder, n, key):
    dest = folder / f"gc{n}_{key}.npy"
    if not dest.exists():
        with urlopen(f"{SOURCE}/graph-coloring-{n}/{FILES[key]}.npy", timeout=60) as stream:
            data = stream.read(4_000_000)
        if hashlib.sha256(data).hexdigest() != DIGESTS[n][key]:
            raise ValueError(f"Unexpected download for {dest}")
        dest.write_bytes(data)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != DIGESTS[n][key]:
        raise ValueError(f"Wrong GRAM revision for {dest}")
    return np.load(dest, allow_pickle=False)


def grade(adj, predictions):
    """A graph passes iff every vertex has an allowed color and every edge is proper."""
    if predictions.shape != adj.shape[:2] or not np.issubdtype(predictions.dtype, np.integer):
        raise ValueError("Expected one integer per vertex")
    i, j = np.triu_indices(adj.shape[1], 1)
    clashes = ((predictions[:, i] == predictions[:, j]) & adj[:, i, j].astype(bool)).sum(1)
    return np.isin(predictions, [0, 1, 2]).all(1) & (clashes == 0), clashes


def structure_ids(graphs):
    """Use degree sequences only for indexing, then check exact graph isomorphism."""
    buckets = defaultdict(list)
    labels = []
    for k, a in enumerate(graphs):
        g = nx.from_numpy_array(a)
        bucket = buckets[tuple(sorted(d for _, d in g.degree()))]
        for representative, other in bucket:
            if nx.is_isomorphic(g, other):
                labels.append(representative)
                break
        else:
            bucket.append((k, g))
            labels.append(k)
    return np.array(labels)


def matched_panel(standard, n, size, draw=0):
    """Draw from the full standard train each time, independently of the training RNG."""
    entropy = [SAMPLE_SEED, n] if draw == 0 else [SAMPLE_SEED, n, draw]
    rng = np.random.default_rng(entropy)
    indices = rng.choice(len(standard["train"]), size=size, replace=False)
    sample = {key: standard[key][indices] for key in ("train", "y", "train_rows", "train_group")}
    for key in ("dev", "dev_rows", "dev_group", "test", "test_group"):
        sample[key] = standard[key]
    if draw:
        sample["draw"] = draw
    return dict(sample, standard_indices=indices, sample_seed=SAMPLE_SEED)


def strict_holdout(eligible_groups, n, draw, dev_groups, dev_size):
    """Uniform draw of whole classes, conditional on both original validation counts."""
    groups, counts = np.unique(eligible_groups, return_counts=True)
    if not (0 < dev_groups < len(groups) and dev_groups <= dev_size < len(eligible_groups)):
        raise ValueError("Invalid validation targets")
    rng = np.random.default_rng([SPLIT_SEED, n, draw])
    for attempt in range(1, 100001):
        indices = rng.permutation(len(groups))[:dev_groups]
        if counts[indices].sum() == dev_size:
            return groups[indices], attempt
    raise ValueError(f"No valid whole-class split for n={n}, draw={draw}")


def prepare(folder, n, repeats=(), strict=()):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    raw, y, test = (load_source(folder, n, key) for key in ("train", "y", "test"))
    if not grade(raw, y)[0].all():
        raise ValueError("Invalid training color")
    # Keep one canonical supervised target per distinct input, with uniform graph weighting.
    graphs, group = np.unique(raw, axis=0, return_inverse=True)
    order = np.lexsort((*y.T[::-1], group.reshape(-1)))
    first = np.unique(group.reshape(-1)[order], return_index=True)[1]
    target_rows = order[first]
    np.testing.assert_array_equal(raw[target_rows], graphs)
    if len(np.unique(np.concatenate([graphs, test]), axis=0)) != len(graphs) + len(test):
        raise ValueError("Duplicate test graphs or training overlap")
    ids = structure_ids(np.concatenate([graphs, test]))
    train_ids, test_ids = np.split(ids, [len(graphs)])
    stats = dict(vertices=n, train_rows=len(raw), original_train=len(graphs), test=len(test),
                 test_structures=len(np.unique(test_ids)),
                 test_seen_in_original=int(np.isin(test_ids, train_ids).sum()))
    for regime in ("standard", "disjoint", *strict):
        if regime == "standard":
            groups, allowed = np.arange(len(graphs)), np.ones(len(graphs), dtype=bool)
        else:
            groups, allowed = train_ids, ~np.isin(train_ids, test_ids)
        metadata = {}
        if regime in STRICT_IDS:
            prior = stats["disjoint"]
            held, attempts = strict_holdout(groups[allowed], n, STRICT_IDS[regime],
                                            prior["dev_structures"], prior["dev"])
            metadata = dict(draw=STRICT_IDS[regime], split_seed=SPLIT_SEED, attempts=attempts)
        else:
            candidates = np.unique(groups[allowed])
            held = np.random.default_rng(SPLIT_SEED).permutation(candidates)[:max(1, round(.1 * len(candidates)))]
        dev = np.flatnonzero(allowed & np.isin(groups, held))
        train = np.flatnonzero(allowed & ~np.isin(groups, held))
        if not len(dev) or not len(train):
            raise ValueError("Empty split")
        seen = np.isin(test_ids, train_ids[train])
        if regime != "standard" and (seen.any() or np.isin(train_ids[train], train_ids[dev]).any()
                                      or np.isin(train_ids[dev], test_ids).any()):
            raise ValueError("Isomorphism leak")
        if regime in STRICT_IDS:
            if len(train) != stats["disjoint"]["train"]:
                raise ValueError("Strict training size changed")
            for part, idx in (("train", train), ("dev", dev)):
                rows = np.column_stack((np.arange(len(idx)), target_rows[idx], train_ids[idx]))
                np.savetxt(folder / f"{regime}_{part}_rows_{n}.csv", rows, fmt="%d", delimiter=",",
                           comments="", header="index,gram_row,structure_id")
        np.savez_compressed(folder / f"{regime}_{n}.npz", train=graphs[train], y=y[target_rows[train]],
                            dev=graphs[dev], test=test, train_rows=target_rows[train],
                            dev_rows=target_rows[dev], train_group=train_ids[train],
                            dev_group=train_ids[dev], test_group=test_ids, **metadata)
        stats[regime] = dict(train=len(train), dev=len(dev), test_seen=int(seen.sum()),
                             train_structures=len(np.unique(train_ids[train])),
                             dev_structures=len(np.unique(train_ids[dev])), **metadata)
    with np.load(folder / f"standard_{n}.npz", allow_pickle=False) as standard:
        for name in ("matched", *repeats):
            sample = matched_panel(standard, n, stats["disjoint"]["train"], SAMPLE_IDS[name])
            np.savez_compressed(folder / f"{name}_{n}.npz", **sample)
            rows = np.column_stack((np.arange(len(sample["train"])), sample["standard_indices"],
                                    sample["train_rows"], sample["train_group"]))
            np.savetxt(folder / f"{name}_rows_{n}.csv", rows, fmt="%d", delimiter=",", comments="",
                       header="subset_index,standard_index,gram_row,structure_id")
            stats[name] = dict(train=len(sample["train"]), dev=len(sample["dev"]),
                               sample_seed=SAMPLE_SEED,
                               test_seen=int(np.isin(test_ids, sample["train_group"]).sum()),
                               train_structures=len(np.unique(sample["train_group"])),
                               dev_structures=stats["standard"]["dev_structures"])
            if name in REPEATS:
                stats[name]["draw"] = SAMPLE_IDS[name]
    (folder / f"split_{n}.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats
