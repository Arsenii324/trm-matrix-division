#!/usr/bin/env python3
"""Replay the released fixed E11 paths through the actual E10 source operators."""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import itertools
import math
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from verify import (HS, MODELS, SEEDS, HERE, REPO, RECEIPT, arrsha, banks, checked,
                    output_grade, require, state_sha)

SRC = REPO / "experiments"
VENDOR = SRC / "S05" / "ebr"
sys.path.insert(0, str(VENDOR))
try:
    from models.energy import EnergyReasoner, SegmentPlan
    from models.layers import CastedLinear, rms_norm
    from models.losses import stablemax_cross_entropy, LossHead
finally:
    del sys.path[0]
require(Path(sys.modules["models.energy"].__file__).resolve().is_relative_to(VENDOR),
        "another EBR vendor already imported")


def source_nodes(source, names):
    """Load exact named project definitions, without historical machine/asset handlers."""
    sr = source.read_text(encoding="utf-8")
    keep = []
    for node in ast.parse(sr).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
            keep.append(node)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                keep.append(node)
    require(len(keep) == len(names), f"narrow source dependency mismatch in {source.name}: {names}")
    return keep


def execute_defs(source, names, ns):
    exec(compile(ast.Module(body=source_nodes(source, names), type_ignores=[]), str(source), "exec"), ns)


def literal(source, name):
    return ast.literal_eval(source_nodes(source, [name])[0].value)


def native_op():
    v = dict(SOURCE=SRC / "S05", yaml=yaml, EnergyReasoner=EnergyReasoner, SegmentPlan=SegmentPlan,
             CastedLinear=CastedLinear, rms_norm=rms_norm, stablemax_cross_entropy=stablemax_cross_entropy, LossHead=LossHead)
    execute_defs(REPO / "ebrbench/vendor.py", ["config"], v)
    v = SimpleNamespace(**v)
    pre = dict(np=np, torch=torch, F=F, dataclass=dataclass)
    execute_defs(REPO / "ebrbench/tasks.py", ["Inputs", "Batch"], pre)
    tasks = SimpleNamespace(Inputs=pre["Inputs"], Batch=pre["Batch"])
    m = dict(torch=torch, nn=nn, v=v)
    execute_defs(REPO / "ebrbench/models.py", ["Rows", "EBR"], m)
    allowed_recipe = lambda task, model, recipe: SimpleNamespace(task=task, model=model, variant=recipe)
    models = SimpleNamespace(Recipe=allowed_recipe, build=m["EBR"])
    net = ModuleType("finite_e11_network")
    net.__dict__.update(np=np, torch=torch, nn=nn, F=F, math=math, patch=patch, tasks=tasks, vendor=v, models=models)
    execute_defs(SRC / "E09/graph/net.py", [
        "WIDTH", "HEADS", "TRAIN_STEPS", "GRADED", "require", "routing_rms",
        "graph_tensors", "unpack", "Routing", "ChainGraph", "GraphStrm",
        "RawRows", "GraphEnergy", "ebr_opts", "build",
    ], net.__dict__)
    local_energy = dict(net=net, torch=torch, nn=nn, F=F)
    execute_defs(SRC / "E10/arms.py", ["FixedInputs"], local_energy)
    execute_defs(SRC / "E10/pairs/context.py", ["LatentTerms"], local_energy)
    return net, local_energy


NET, ENERGY = native_op()
ARM = {m: RECEIPT["fits"][f"{m}-11"]["eval_descent_alpha"] for m in MODELS}


def new_actor(model):
    require(model in MODELS, "only the three registered finite E11 fits")
    if model == "strm":
        return NET.build("strm", True, 0)
    actor = NET.build("ebr", True, ARM[model])
    level = actor.head.model.inner.level
    require(ARM[model] == level.config.step_size, "the native eval alpha is level.config.step_size")
    level.energy = ENERGY["FixedInputs"]("clamp", 4.) if model == "attention" else ENERGY["LatentTerms"]("raw")
    return actor


def actor(model, seed):
    m = new_actor(model)
    info = RECEIPT["fits"][f"{model}-{seed}"]
    s = checked(info)
    require(state_sha(s) == info["state_sha256"], f"{model}-{seed}: state fingerprint")
    require(info["model_parameters"] == sum(x.numel() for x in m.parameters()), "wrong parameterization")
    m.load_state_dict({k: torch.from_numpy(v) for k, v in s.items()}, strict=True)
    return m


def original_loop():
    w = SRC / "E11/wider_chain_replay.py"
    wide = dict(np=np, torch=torch, F=F, net=NET)
    execute_defs(w, ["graph", "unpack", "bind"], wide)
    rng = dict(np=np)
    execute_defs(SRC / "E09/graph/fit.py", ["step_rng"], rng)
    src = SRC / "E11/extended_64.py"
    defn, = source_nodes(src, ["track"])
    lines = src.read_text().splitlines(keepends=True)
    raw = "".join(lines[defn.decorator_list[0].lineno - 1:defn.end_lineno])
    for before, after in (*literal(w, "MODS"), *literal(SRC / "E11/wider_K128_native.py", "DIMS")):
        require(raw.count(before) == 1, f"exact native clock substitution drift: {before}")
        raw = raw.replace(before, after)
    require(hashlib.sha256(raw.encode()).hexdigest() == RECEIPT["original_custody_sha256"]["K128_loop_adapted_source"],
            "adapted K128 recurrent source must match original lock byte for byte")
    scope = dict(net=NET, fit=SimpleNamespace(step_rng=rng["step_rng"]), np=np, torch=torch,
                 time=time, hashlib=hashlib, guard=lambda: None)
    exec(compile(raw, str(src) + ":native-shape-and-clock", "exec"), scope)
    return wide, scope


def replay(h, model, seed, cap):
    d = banks(h)
    base = checked(RECEIPT["signed_return_files"][str(h)])[f"{model}-{seed}"]
    expected = np.unpackbits(base, axis=-1, count=2 * h + 1, bitorder="little")[:, :, :cap]
    r = RECEIPT["K64_K128_receipts"][f"H{h}-{model}-{seed}"]
    m = actor(model, seed)
    width, native = original_loop()
    native["CAP"] = tuple(range(1, cap + 1))
    m.eval()
    B = {12: 32, 24: 32, 64: 16}[h]
    values, clocks = [], []
    with patch.object(NET, "unpack", width["unpack"]), patch.object(NET.RawRows, "bind", width["bind"]):
        for view in (0, 1):
            o = width["graph"](d["A"], d["b"][:, view], d["known"])
            a, clock = native["shape_track"](m, model, o, seed, ARM[model], B, cap)
            require(clock["actual_module_calls"] == 64 // B * cap and clock["native_starts"] == r["EBR_start_sha256"],
                    "physical calls or paired random start changed")
            values.append(a)
            clocks.append(clock["cpu"])
    a = np.stack(values, axis=1)
    mismatch = int(np.count_nonzero((a > 0) != expected))
    digest = arrsha(a)
    exact = digest == r["K128_float_array_sha256" if cap == 128 else "K64_prefix_float_sha256"]
    q, distal, _ = output_grade(d, h, a > 0)
    print(f"H{h} {model} s{seed} K{cap}: {q[:, -1].sum()}/64 full, {distal[:, -1, -1].sum()}/64 far; "
          f"{mismatch} sign mismatches / {a.size}; native float array SHA exact={exact}; "
          f"CPU {sum(clocks):.3f}s", flush=True)
    return mismatch, exact


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "Run one named or all frozen actors from this checkout; no training, downloads or output writes. "
        "Float hashes can differ across Torch builds/CPUs; all sign differences are explicitly reported."
    ))
    p.add_argument("--H", type=int, choices=HS, action="append", required=True, help="length, repeat for more")
    p.add_argument("--model", choices=MODELS, action="append", required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, action="append", required=True)
    p.add_argument("--K", type=int, choices=(64, 128), default=128)
    p.add_argument("--require-float-sha", action="store_true", help="fail also on any native float fingerprint mismatch")
    a = p.parse_args()
    torch.set_num_threads(1)
    bad = False
    for h, m, s in itertools.product(dict.fromkeys(a.H), dict.fromkeys(a.model), dict.fromkeys(a.seed)):
        mismatch, exact = replay(h, m, s, a.K)
        bad |= bool(mismatch or (a.require_float_sha and not exact))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
