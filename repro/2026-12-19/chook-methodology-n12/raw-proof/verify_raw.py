#!/usr/bin/env python3
'''Fixed-12, no-solver verifier for already produced Chook-method TRAIN/DEV returns.'''
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ACTORS = ("strm", "pairs")
GEOMETRIES = ("regular", "nonregular")
ROLES = ("train", "dev")
AGES = (160, 320, 640, 1280)
K = (1, 2, 4, 8, 12, 16, 20, 22, 24, 32, 48, 64, 96, 128)
MODE_KEYS = ("arm", "role", "age", "K")
KEY_RECIPE = b"R25-CH3x-fixed-training-readout-v0:"
INPUT_KEYS = {"A", "b", "truth", "known", "active", "ids", "native_triples",
              "native_rhs", "source_to_physical", "row_order"}
RETURN_KEYS = {"train_boards", "train_ids", "dev_boards", "dev_ids", "caps"}


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def verify_custody():
    m = json.loads((HERE / "FILE-MANIFEST.json").read_bytes())
    require(m["scope"] == "fixed n=m=12 synthetic TRAIN/DEV exact raw", "wrong evidence scope")
    wanted = {"RESULT.md", "train-dev-counts.csv", "raw-proof/README.md",
              "raw-proof/verify_raw.py", "raw-proof/cold-data-summary.json",
              "raw-proof/strm-prediction-modes.csv", "raw-proof/optimizer-work.csv"}
    wanted |= {f"raw-proof/inputs/{g}-{r}.npz" for g in GEOMETRIES for r in ROLES}
    wanted |= {f"raw-proof/returns/{a}-{g}-i{i}.npz" for a in ACTORS for g in GEOMETRIES for i in AGES}
    require(set(m["files"]) == wanted, "manifest permits unexpected files")
    for rel, expected in m["files"].items():
        p = BASE / rel
        require(p.is_file() and not p.is_symlink(), f"bad source path {rel}")
        b = p.read_bytes()
        require(len(b) == expected["bytes"] and hashlib.sha256(b).hexdigest() == expected["sha256"],
                f"changed bytes: {rel}")


def load_banks():
    banks = {}
    all_ids = set()
    for g in GEOMETRIES:
        for role in ROLES:
            cnt = 512 if role == "train" else 128
            with np.load(HERE / f"inputs/{g}-{role}.npz", allow_pickle=False) as z:
                require(set(z.files)==INPUT_KEYS and len(z.files)==len(INPUT_KEYS), "unexpected input fields")
                a, b, y, p, active, ids = (z[k] for k in ("A", "b", "truth", "known", "active", "ids"))
            require(a.shape==(cnt,12,81) and b.shape==(cnt,12) and y.shape==(cnt,81)
                    and p.shape==(cnt,1,81) and active.shape==(cnt,81) and ids.shape==(cnt,), "input dimensions")
            require(a.dtype==b.dtype==y.dtype==np.uint8 and active.dtype==bool
                    and p.dtype==np.int8 and ids.dtype==np.dtype("S64"), "input dtype")
            require(np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all() and np.isin(y,[0,1]).all(),
                    "non-binary source field")
            require((a.sum(-1)==3).all() and (active.sum(-1)==12).all() and not (a.astype(bool)&~active[:,None]).any(),
                    "wrong ternary or active shape")
            require(np.array_equal(p[:,0],np.where(active,-1,0)) and not y[~active].any(),
                    "unexpected known active values or wrong inert bits")
            require(np.array_equal((a*y[:,None]).sum(-1)&1,b), "reference witness not valid")
            require(len(set(ids))==cnt and set(ids).isdisjoint(all_ids), "duplicated named geometry")
            all_ids.update(ids)
            ix = (sorted(range(cnt),key=lambda j:hashlib.sha256(KEY_RECIPE+bytes(ids[j])).digest())[:128]
                  if role=="train" else list(range(cnt)))
            banks[g,role]=tuple(v[ix] for v in (a,b,y,active,ids))
    return banks


def check_scores():
    banks=load_banks()
    with (BASE/"train-dev-counts.csv").open(newline="") as src:
        rows=list(csv.DictReader(src))
    scores={(r["actor"],r["geometry"],r["role"],int(r["update"]),int(r["K"])):r for r in rows}
    require(len(scores)==len(rows)==448,"wrong number of count cells")
    with (HERE/"strm-prediction-modes.csv").open(newline="") as src:
        raw_modes=list(csv.DictReader(src))
    modes={(r["arm"],r["role"],int(r["age"]),int(r["K"])):r for r in raw_modes}
    require(len(modes)==len(raw_modes)==224,"wrong number of prediction mode cells")
    total=0
    for actor in ACTORS:
        for g in GEOMETRIES:
            for age in AGES:
                path=HERE/f"returns/{actor}-{g}-i{age}.npz"
                with np.load(path,allow_pickle=False) as z:
                    require(set(z.files)==RETURN_KEYS and len(z.files)==len(RETURN_KEYS)
                            and tuple(z["caps"])==K,"unregistered return fields or inference cuts")
                    for role in ROLES:
                        a,b,y,active,ids=banks[g,role]
                        q=z[role+"_boards"]
                        require(np.array_equal(z[role+"_ids"],ids),"raw return order wrong")
                        require(q.shape==(128,14,11) and q.dtype==np.uint8 and not (q[:,:,-1]&254).any(),
                                "packed width/type or trailing bits")
                        x=np.unpackbits(q,axis=-1,count=81,bitorder="little")
                        require(not (x.astype(bool)&~active[:,None]).any(),"inert sites changed")
                        lit=((x.astype(np.int16)@a.astype(np.int16).transpose(0,2,1))&1)==b[:,None]
                        equal=(x==y[:,None])
                        require(np.array_equal(lit.all(-1),equal.all(-1)),"literal and unique witness disagree")
                        ones=(x&active[:,None]).sum(-1)
                        for j,k in enumerate(K):
                            row=scores.pop((actor,g,role,age,k))
                            observed=(int(lit[:,j].all(-1).sum()),int(lit[:,j].sum()),
                                      int((equal[:,j]&active).sum()))
                            expected=tuple(int(row[t]) for t in ("whole","clauses_correct","free_bits_correct"))
                            require(observed==expected and (int(row["n_cases"]),int(row["clauses_total"]),
                                    int(row["free_bits_total"]))==(128,1536,1536),
                                    f"numeric difference: {actor}/{g}/{role}/{age}/{k}")
                            if actor=="strm":
                                m=modes.pop((g,role,age,k))
                                n0,n1=int((ones[:,j]==0).sum()),int((ones[:,j]==12).sum())
                                values=(n0,n1,128-n0-n1,int(ones[:,j].sum()),1536,observed[0])
                                fields=("all_zero_word","all_one_word","mixed_word","predicted_active_ones",
                                        "bits_total","exact_whole")
                                require(values==tuple(int(m[v]) for v in fields),"stored prediction modes differ")
                            total+=128
    require(not scores and not modes and total==57344,"coverage incomplete")
    print("Verified 448 score rows and 57,344 stored TRAIN/DEV decisions. No model or solver run.")


if __name__=="__main__":
    verify_custody()
    check_scores()
