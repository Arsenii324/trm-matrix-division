"""Regrade archived GRAM runs, optionally replaying all compact checkpoints on CPU."""
import argparse
import hashlib
import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from ebrbench.coloring_data import FILES, REPEATS, STRICT, prepare
from scripts import verify_coloring, verify_coloring_segments
from coloring_original import audit
from graph_coloring import score

EVIDENCE_SHA256 = "d4ca97884aa8768177b876221b21f659fb243beb312dd3058aa93030c5bee389"
PREDICTIONS = ("coloring_disjoint/predictions_", "coloring_segments/predictions/")


def compare(path, work):
    expected = HERE / path.relative_to(work)
    if path.read_text().splitlines() != expected.read_text().splitlines():
        raise ValueError(f"Mismatch in {expected}")


def extract_weights(work):
    """Require one checkpoint per run in each archive before loading tensors."""
    folders = {p.parent.relative_to(work) for p in work.rglob("train.json")}
    weights = HERE / "weights"
    lines = (weights / "SHA256SUMS").read_text().splitlines()
    hashes = {name: digest for digest, name in map(str.split, lines)}
    for kind in ("final", "dev"):
        path = weights / f"{kind}.zip"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[path.name]:
                raise ValueError(f"Unexpected archive checksum for {path.name}")
        with zipfile.ZipFile(path) as saved:
            expected = {(folder / f"{kind}.pt").as_posix() for folder in folders}
            paths = saved.namelist()
            if len(paths) != 390 or set(paths) != expected:
                raise ValueError(f"Unexpected checkpoint list in {path.name}")
            saved.extractall(work)


def replay_weights(work, compact, segments):
    """Run the original evaluators without reusing any archived predictions."""
    from ebrbench import coloring_eval, coloring_segment_eval

    extract_weights(work)
    coloring_eval.evaluate(compact)
    coloring_segment_eval.evaluate(
        compact, segments, coloring_segment_eval.PANELS, coloring_segment_eval.METHODS
    )
    for table in (HERE / compact.name).glob("*.csv"):
        compare(compact / table.name, work)
    with zipfile.ZipFile(HERE / "evidence.zip") as saved:
        for name in saved.namelist():
            if not name.startswith(PREDICTIONS):
                continue
            with (
                np.load(io.BytesIO(saved.read(name)), allow_pickle=False) as expected,
                np.load(work / name, allow_pickle=False) as actual,
            ):
                if set(expected.files) != set(actual.files):
                    raise ValueError(f"Unexpected fields in {name}")
                for key in expected.files:
                    np.testing.assert_array_equal(actual[key], expected[key], err_msg=f"{name}: {key}")
    print("PASS: all 780 compact checkpoints reproduced the archived predictions.")


def regrade(work, data, replay=False):
    archive = HERE / "evidence.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != EVIDENCE_SHA256:
        raise ValueError("Unexpected coloring archive")
    with zipfile.ZipFile(archive) as saved:
        members = saved.namelist()
        if replay:
            members = [p for p in members if not p.startswith(PREDICTIONS)]
        saved.extractall(work, members=members)
    compact = work / "coloring_disjoint"
    segments = work / "coloring_segments"
    published = work / "graph_coloring"
    # All models in a paired fit share the same batch schedule. Store each
    # distinct sequence once and check its contents in the original graders.
    for path in work.rglob("train.json"):
        key = json.loads(path.read_text())["batches_sha256"]
        shutil.copyfile(work / "batches" / f"{key}.npy", path.with_name("batches.npy"))
    inputs = compact / "data"
    inputs.mkdir()
    for n in (8, 10):
        if data is not None:
            for key in FILES:
                name = f"gc{n}_{key}.npy"
                shutil.copyfile(data / name, inputs / name)
        # Checks all six source hashes and reconstructs every split.
        prepare(inputs, n, REPEATS, STRICT)
        test = np.load(inputs / f"gc{n}_test.npy", allow_pickle=False)
        for seed in range(3):
            path = published / f"predictions_{n}_s{seed}.npz"
            with np.load(path, allow_pickle=False) as outputs:
                dsatur, ebr = outputs["dsatur"], outputs["ebr"]
            np.savez_compressed(path, adj=test, dsatur=dsatur, ebr=ebr)
    for source in (HERE / compact.name / "data").iterdir():
        if source.suffix in (".csv", ".json"):
            compare(inputs / source.name, work)
    if replay:
        replay_weights(work, compact, segments)
        checkpoint_hashes = None  # The segment verifier checks the actual .pt files.
    else:
        for table in (HERE / compact.name).glob("*.csv"):
            shutil.copyfile(table, compact / table.name)
        hashes = json.loads((work / "checkpoint_hashes.json").read_text())
        checkpoint_hashes = {work / name: value for name, value in hashes.items()}
    verify_coloring.verify(compact, verify_structures=True)
    verify_coloring_segments.verify(compact, segments, checkpoint_hashes=checkpoint_hashes)
    for name in ("scores.csv", "per_split.csv", "transfer_audit.csv", "summary.csv"):
        compare(segments / name, work)
    score.main(published)
    compare(published / "coloring.csv", work)
    results = {str(n): audit.collect(n, root=work) for n in (8, 10)}
    if results != json.loads((HERE / "coloring_original/results.json").read_text()):
        raise ValueError("Mismatch in report data")
    print("PASS: compact fits, segment controls, released EBR, DSATUR and pilot records.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the pilot assertions are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Local six GRAM arrays. Otherwise download pinned arrays.")
    parser.add_argument("--replay", action="store_true", help="Recompute compact predictions from both weight archives.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        regrade(Path(work), args.data, args.replay)
