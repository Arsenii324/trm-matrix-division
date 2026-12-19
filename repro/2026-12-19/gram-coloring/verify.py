"""Regrade the archived GRAM runs without training or loading model weights."""
import argparse
import hashlib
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


def compare(path, work):
    expected = HERE / path.relative_to(work)
    if path.read_text().splitlines() != expected.read_text().splitlines():
        raise ValueError(f"Mismatch in {expected}")


def regrade(work, data):
    archive = HERE / "evidence.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != EVIDENCE_SHA256:
        raise ValueError("Unexpected coloring archive")
    with zipfile.ZipFile(archive) as saved:
        saved.extractall(work)
    compact = work / "coloring_disjoint"
    segments = work / "coloring_segments"
    published = work / "graph_coloring"
    # All models in a paired fit share the same batch schedule. Store each
    # distinct sequence once and check its contents in the original graders.
    for path in work.rglob("train.json"):
        key = json.loads(path.read_text())["batches_sha256"]
        shutil.copyfile(work / "batches" / f"{key}.npy", path.with_name("batches.npy"))
    for table in (HERE / compact.name).glob("*.csv"):
        shutil.copyfile(table, compact / table.name)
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
    verify_coloring.verify(compact, verify_structures=True)
    hashes = json.loads((work / "checkpoint_hashes.json").read_text())
    verify_coloring_segments.verify(
        compact, segments, checkpoint_hashes={work / name: value for name, value in hashes.items()}
    )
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
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        regrade(Path(work), args.data)
