"""Regrade the saved colorings with NumPy. No neural network or download needed."""
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PANELS = {
    8: (255, "e04461d25ee508bd228b335114a2a507c3e77dfc354273c54fd2d83706736681"),
    10: (192, "97815d8cf86ef714b0a8aae8c4e055e3cbd80cc1dce7096d25dce143da441b9c"),
}


def grade(adj, y):
    """y has dimensions steps x graphs x vertices. Count an undirected edge once."""
    i, j = np.triu_indices(adj.shape[1], 1)
    bad = ~np.isin(y, (0, 1, 2)).all(axis=-1)
    clashes = ((y[..., i] == y[..., j]) & adj[:, i, j].astype(bool)).sum(axis=-1)
    return (~bad & (clashes == 0)), clashes, bad


def verify(n, seed, folder=HERE):
    size, digest = PANELS[n]
    with np.load(folder / f"predictions_{n}_s{seed}.npz", allow_pickle=False) as f:
        adj, dsatur, ebr = f["adj"], f["dsatur"], f["ebr"]
    buf = io.BytesIO()
    np.save(buf, adj, allow_pickle=False)
    if hashlib.sha256(buf.getvalue()).hexdigest() != digest:
        raise ValueError(f"Different GRAM test inputs for {n} vertices")
    if adj.shape != (size, n, n) or dsatur.shape != (size, n) or ebr.shape != (84, size, n):
        raise ValueError("Unexpected output dimensions")
    if len(np.unique(adj, axis=0)) != size:
        raise ValueError("Duplicate graph")
    return adj, dsatur, ebr


def main(folder=HERE):
    rows = []
    for n in PANELS:
        for seed in range(3):
            adj, dsatur, ebr = verify(n, seed, folder)
            if seed == 0:
                first = dsatur
                ok, conflicts, bad = grade(adj, first[None])
                rows.append((n, "DSATUR", "", "", len(adj), int(ok.sum()), int(conflicts.sum()), int(bad.sum())))
            else:
                np.testing.assert_array_equal(dsatur, first)
            ok, conflicts, bad = grade(adj, ebr)
            for step in range(len(ok)):
                rows.append((n, "EBR", seed, step + 1, len(adj), ok[step].sum(),
                             conflicts[step].sum(), bad[step].sum()))
            complete = np.flatnonzero(ok.all(1)) + 1
            print(f"{n} vertices / seed {seed} / first full step {next(iter(complete), None)} "
                  f"/ at steps 21, 42, 63, 84: {ok[20::21].sum(1)} / conflicts at 84: {conflicts[-1].sum()}")
    with (folder / "coloring.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["vertices", "method", "inference_seed", "step", "graphs", "solved",
                         "conflicting_edges", "graphs_outside_palette"])
        writer.writerows(rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory produced by replay.py")
    main(parser.parse_args().out)
