#!/usr/bin/env python3
"""NumPy-only cold grade of the released R64–R128 E11 witness signs."""
from pathlib import Path
from hashlib import sha256
import csv
import importlib.util
import itertools
import json
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
HS, MODELS, SEEDS = (12, 24, 64), ("strm", "attention", "pairs"), (11, 29, 53)
RECEIPT = json.loads((HERE / "receipt.json").read_bytes())


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def arrsha(blob):
    return sha256(np.ascontiguousarray(blob).tobytes()).hexdigest()


def state_sha(state):
    h = sha256()
    for name in sorted(state):
        h.update(name.encode() + b"\0")
        h.update(np.ascontiguousarray(state[name]).tobytes())
    return h.hexdigest()


def checked(meta):
    path = HERE / meta["path"]
    require(path.is_file() and path.stat().st_size == meta["bytes"] and sha(path) == meta["sha256"],
            f"release bytes changed: {path.name}")
    with np.load(path, allow_pickle=False) as z:
        a = dict(z)
    if "exact_array_sha256" in meta:
        require({k: arrsha(v) for k, v in a.items()} == meta["exact_array_sha256"],
                f"bank arrays differ: {path.name}")
    return a


def banks(h):
    require(h in HS, "wide bank only covers H12, H24, H64")
    return checked(RECEIPT["frozen_roles"][f"H{h}"])


def path_truth(d, h):
    """Recover each one-unknown chain directly from three-literal support."""
    A, B, K = (d[k] for k in ("A", "b", "known"))
    n = 2 * h + 1
    require(A.shape == (64, h, n) and B.shape == (64, 2, h) and K.shape == (64, n), "wide input shape")
    require(np.isin(A, (0, 1)).all() and np.isin(B, (0, 1)).all() and np.isin(K, (-1, 0, 1)).all(),
            "binary input / observed pin encoding")
    require((A.sum(-1) == 3).all() and ((K < 0).sum(1) == h).all()
            and (A.sum(1)[K >= 0] == 1).all(), "not the declared no-pin-reuse single-path panel")
    vertices = np.nonzero(A)[2].reshape(64, h, 3)
    path, truth = np.zeros((64, h), dtype=np.int16), np.repeat(K[:, None, :], 2, axis=1)
    signatures = set()
    for i, (rows, pins) in enumerate(zip(vertices, K, strict=True)):
        sig = (tuple(sorted(tuple(r.tolist()) for r in rows)), tuple(pins < 0))
        require(sig not in signatures, "repeated named graph")
        signatures.add(sig)
        unknown = set(np.flatnonzero(pins < 0))
        pending = set(range(h))
        for t in range(h):
            due = [(r, q) for r in pending if len(q := unknown.intersection(rows[r])) == 1]
            require(len(due) == 1, "expected exactly one next unknown")
            row, new = due[0]
            free = next(iter(new))
            row_free = set(rows[row]).intersection(np.flatnonzero(pins < 0))
            require(row_free == ({free} if t == 0 else {free, path[i, t - 1]}), "not a single simple path")
            require((B[i, 0, row] != B[i, 1, row]) == (t == 0), "edit is not the first factor only")
            rest = rows[row][rows[row] != free]
            truth[i, :, free] = B[i, :, row] ^ np.bitwise_xor.reduce(truth[i, :, rest], axis=0)
            unknown.remove(free)
            pending.remove(row)
            path[i, t] = free
    require(np.array_equal(truth[:, 0] != truth[:, 1], K < 0), "truth did not flip exactly the H free bits")
    require(not (truth < 0).any(), "unspecified grade truth")
    return vertices, path, truth


def output_grade(d, h, signs):
    vertices, path, truth = path_truth(d, h)
    p = d["known"]
    require(signs.ndim == 4 and signs.shape[:2] == (64, 2) and signs.shape[-1] == 2 * h + 1
            and np.isin(signs, [0, 1]).all(), "unaligned witness signs")
    # Original E11 pins-only overwrite; no predicted free bit can be fixed here.
    word = np.where(p[:, None, None] < 0, signs, p[:, None, None]).astype(np.int8)
    row_lookup = (np.arange(64)[:, None, None, None], np.arange(2)[None, :, None, None],
                  np.arange(word.shape[2])[None, None, :, None])
    r0, r1, r2 = (word[(*row_lookup, vertices[:, None, None, :, j])] for j in range(3))
    each = (r0 ^ r1 ^ r2) == d["b"][:, :, None, :]
    whole = each.all(axis=3).all(axis=1)
    # Independent grade by both target words catches metric or pin-axis mistakes.
    require(np.array_equal(whole, (word == truth[:, :, None, :]).all(axis=(1, 3))),
            "signed rows and reconstructed witness disagree")
    target = np.broadcast_to(path[:, None, None, :], (64, 2, word.shape[2], h))
    right = (word == truth[:, :, None, :])
    profile = np.take_along_axis(right, target, -1).all(axis=1)
    outputs = np.take_along_axis(word, target, -1)
    return whole, profile, (outputs[:, 0] != outputs[:, 1])


def verify_width():
    kcsv = {}
    with (HERE.parent / "whole-far-steps-128.csv").open(newline="") as f:
        for x in csv.DictReader(f):
            key = int(x["equations_H"]), x["model"], int(x["physical_K"])
            require(key not in kcsv, "duplicate aggregate row")
            require(int(x["paired_geometries_times_seeds"]) == 192, "wrong printed denominator")
            whole, far = (int(x[f"{m}_both_count"]) for m in ("whole", "far"))
            for k, v in (("whole", whole), ("far", far)):
                require(abs(float(x[f"{k}_both_percent"]) - 100 * v / 192) < 1e-10, "bad percentage")
            kcsv[key] = (whole, far)
    distance = {}
    with (HERE.parent / "propagation-by-distance-64.csv").open(newline="") as f:
        for x in csv.DictReader(f):
            alias = {"STRM": "strm", "EBR-attention": "attention", "EBR-pair": "pairs"}
            m = alias.get(x["model"], x["model"].lower())
            key = int(x["equations_H"]), m, int(x["actual_update_K"]), int(x["distance"])
            require(key not in distance and int(x["paired_cases"]) == 192, "duplicate/unaligned distance grade")
            distance[key] = int(x["both_versions_correct"]), int(x["any_sign_flip"])
    genpath = REPO / "experiments" / "E11" / "wider_chain_inputs.py"
    spec = importlib.util.spec_from_file_location("e11_wide_native_generator", genpath)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    witnesses = 0
    for h in HS:
        d = banks(h)
        # Exact deterministic reconstruction, not just another sample from the same family.
        regen = generator.generate(h)
        require(all(np.array_equal(d[key], regen[key]) for key in ("A", "b", "known")),
                f"H{h} archived inputs not reconstructed")
        ret = checked(RECEIPT["signed_return_files"][str(h)])
        require(set(ret) == {f"{m}-{s}" for m, s in itertools.product(MODELS, SEEDS)}, "missing fit")
        for m in MODELS:
            full = np.zeros(128, dtype=np.int64)
            joint = np.zeros((128, h), dtype=np.int64)
            flip = np.zeros_like(joint)
            for s in SEEDS:
                tag = f"H{h}-{m}-{s}"
                packed = ret[f"{m}-{s}"]
                rec = RECEIPT["K64_K128_receipts"][tag]
                require(arrsha(packed) == rec["packed_return_sha256"], f"{tag} binary trace changed")
                mask = np.unpackbits(packed, axis=-1, count=2 * h + 1, bitorder="little")
                require(list(mask.shape) == rec["shape"], f"{tag} binary shape changed")
                wf, jp, fp = output_grade(d, h, mask)
                full += wf.sum(0)
                joint += jp.sum(0)
                flip += fp.sum(0)
                witnesses += mask.shape[0] * mask.shape[1] * mask.shape[2]
            for k in range(1, 129):
                require(kcsv.pop((h, m, k), None) == (int(full[k - 1]), int(joint[k - 1, -1])),
                        f"H{h} {m} K{k} whole/far counts or CSV row mismatch")
            for k, j in itertools.product(range(1, 65), range(1, h + 1)):
                require(distance.pop((h, m, k, j), None) == (int(joint[k - 1, j - 1]), int(flip[k - 1, j - 1])),
                        f"H{h} {m} K{k} distance {j} correctness/flip count mismatch")
    require(not kcsv and not distance and witnesses == 442368, "incomplete/extra rows")
    return witnesses


def verify_small():
    hashes = json.loads((HERE / "sources.json").read_bytes())["recorded_source_sha256"]
    for path, digest in hashes.items():
        require(sha(REPO / path) == digest, f"source fingerprint changed: {path}")
    for name, rec in RECEIPT["frozen_roles"].items():
        if not name.startswith("H"):
            d = checked(rec)
            used = d["A"].sum(1)
            pins = d["known"] if d["known"].ndim == 2 else d["known"][:, 0]
            no_reuse = ((used <= 1) | (pins < 0)).all(axis=1)
            group = d["pos"].max(1) if "pos" in d else d["group"]
            composition = [
                dict(depth_or_group=int(g), count=int(np.sum(group == g)),
                     known_anchors_never_reused=int(np.sum((group == g) & no_reuse)))
                for g in np.unique(group)
            ]
            require(composition == RECEIPT["input_composition"][name], f"{name}: corpus composition mismatch")
    for info in RECEIPT["fits"].values():
        state = checked(info)
        require(state_sha(state) == info["state_sha256"], "terminal tensor fingerprint mismatch")
    recs = list(RECEIPT["K64_K128_receipts"].values())
    require(len(recs) == 27 and sum(x["K64_all_float_values_identical"] for x in recs) == 14966784
            and sum(x["K128_npz_bytes"] for x in recs) == 106965051, "native receipt carry counts")
    ret = checked(RECEIPT["e10_neural_test_returns"])
    test = checked(RECEIPT["frozen_roles"]["test-E10"])
    shape = test["pos"].max(1)
    n = 0
    for x in RECEIPT["E10_counts"]:
        bits = np.unpackbits(ret.pop(f"{x['model']}-{x['seed']}-{x['K']}"), bitorder="little", axis=-1)
        require(((test["known"] < 0) | (test["known"] == bits)).all(), "E10 saved pins changed")
        okay = (((test["A"][:, :6] * bits[:, None]).sum(-1) & 1) == test["b"][:, :6]).all(1)
        grade = [int(okay[shape == d].sum()) for d in (1, 3, 6)]
        require(grade == x["correct_by_depth_1_3_6"], "E10 archive count mismatch")
        n += len(bits)
    require(not ret, "extra E10 saved outputs")
    return n


if __name__ == "__main__":
    print(f"PASS: {verify_width():,} raw wide witnesses, 1,152 whole/far and 19,200 K1–64 sign-grade rows")
    print(f"PASS: {verify_small():,} fresh E10 recorded witnesses, 9 exact state fingerprints, and input/custody manifests")
