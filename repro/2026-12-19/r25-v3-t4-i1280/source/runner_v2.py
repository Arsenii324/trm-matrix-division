#!/usr/bin/env python3
"""Authentic E11 public-source fresh-parameter runner on the fixed synthetic N12/N24 panels."""
from __future__ import annotations

import argparse
import ast
import copy
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

# Required for deterministic CUDA GEMM; no device is probed in module import.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

PUBLIC = "563b42c5b1d4eef7cc82c81f3da2c56347b115b4"
MODELS = ("strm", "attention", "pairs")
ACT = {12: (18, 21, 24), 24: (36, 42, 48)}
ARM = {"strm": 0.0, "attention": 64.0, "pairs": 32.0}
LR = {"strm": 0.0014, "attention": 0.003, "pairs": 0.0014}
AMBIENT = 81
VIEWS = {12: (0, 4, 8), 24: (0, 8, 16)}
TRAIN_N = (1024, 1024, 1024)
DEV_N = (96, 96, 96)
TRAIN_MONITOR_N = 96
EVAL_ALPHA = {"strm": 0.0, "attention": 64.0, "pairs": 48.0}
STEPS = (80, 160, 320, 640, 1280)
EVAL = (8, 16, 32, 64, 96, 128)
MAX_K = 128
PLAN = "r25-public-only-ambient81-602020-nested503515-v1"
VENDOR_FILES = ("__init__.py", "energy.py", "attention.py", "layers.py", "losses.py", "sxm.py")
CORE_FILES = (
    "repro/2026-12-19/e11-steps/evidence/run.py",
    "ebrbench/vendor.py", "ebrbench/models.py", "ebrbench/tasks.py",
    "experiments/E09/graph/net.py", "experiments/E10/arms.py", "experiments/E10/pairs/context.py",
    "experiments/S05/ebr/config/arch/ebr.yaml", "experiments/S05/ebr/LICENSE",
) + tuple("experiments/S05/ebr/models/" + n for n in VENDOR_FILES)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def h(b):
    return hashlib.sha256(b).hexdigest()


def sha(path):
    return h(path.read_bytes())


def array_hash(a):
    x = np.ascontiguousarray(a)
    return h(str(x.dtype).encode()+b"|"+repr(tuple(x.shape)).encode()+b"|"+x.tobytes())


def selected_defs(path, names):
    nodes=[x for x in ast.parse(path.read_text(encoding="utf-8")).body
           if isinstance(x, ast.FunctionDef) and x.name in names]
    require({x.name for x in nodes} == set(names), f"public source definitions drift in {path.name}")
    return compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec")


def source(root, lock):
    root, lock = Path(root).resolve(), Path(lock).resolve()
    doc = json.loads(lock.read_bytes())
    commit = doc.get("public_commit") or doc.get("commit") or doc.get("commit_sha") or doc.get("public_commit_sha")
    files = doc.get("files") or doc.get("sha256") or doc.get("source_sha256") or doc.get("shas")
    require(commit == PUBLIC and isinstance(files,dict),"need the pinned public-only source manifest")
    verified = {}
    for rel in CORE_FILES:
        expect = files.get(rel)
        if isinstance(expect,dict):expect=expect.get("sha256") or expect.get("sha")
        actual = sha(root/rel)
        require(isinstance(expect,str) and actual==expect, f"source not bound to public manifest: {rel}")
        verified[rel]=actual
    # Math backend never requests the optional GPU fused kernel; check optional source blobs anyway.
    for rel, expected in files.items():
        if isinstance(expected,dict):expected=expected.get("sha256") or expected.get("sha")
        q = root/rel
        require(q.resolve().is_relative_to(root) and q.is_file() and sha(q)==expected,
                f"source-only manifest member changed: {rel}")
    vendor = root/"experiments/S05/ebr"
    sys.path.insert(0,str(vendor))
    try:
        from models.energy import EnergyReasoner, SegmentPlan
        from models.layers import CastedLinear, rms_norm
        from models.losses import stablemax_cross_entropy, LossHead
    finally:
        del sys.path[0]
    for name in ("models.energy","models.layers","models.losses","models.attention","models.sxm"):
        require(Path(sys.modules[name].__file__).resolve().is_relative_to(vendor),"foreign imported operator")
    scope=dict(np=np,torch=torch,nn=nn,F=F,yaml=yaml,dataclass=dataclass,math=math,ModuleType=ModuleType,
               SimpleNamespace=SimpleNamespace,patch=patch,ast=ast,REPO=root,SRC=root/"experiments",ARM=ARM,MODELS=MODELS,
               EnergyReasoner=EnergyReasoner,SegmentPlan=SegmentPlan,CastedLinear=CastedLinear,rms_norm=rms_norm,
               stablemax_cross_entropy=stablemax_cross_entropy,LossHead=LossHead,require=require)
    p=root/"repro/2026-12-19/e11-steps/evidence/run.py"
    exec(selected_defs(p,("source_nodes","execute_defs","native_op","new_actor")),scope)
    net, energies = scope["native_op"]()
    scope.update(NET=net,ENERGY=energies)
    raw_unpack,raw_bind=net.unpack,net.RawRows.bind
    def unpack(x):
        m=(x.shape[-1]-3)//2
        require(m>=6 and x.shape[-1]==2*m+3, "integral physical factor count")
        return x[...,:3],(x[...,3:3+m]>.5).transpose(1,2),x[:,0,3+m:]
    def bind(self,batch):
        x=batch.inputs.features
        d=x.device
        n=x.shape[1]
        require(batch.ix.device==d and batch.inputs.pins.device==d,"mixed devices in native graph input")
        if self._bound is not batch.inputs or self.flat.device!=d:
            self._bound=batch.inputs
            self.flat=x.flatten(0,1)
        return (batch.ix[:,None]*n+torch.arange(n,device=d)[None]).long()
    net.unpack=unpack
    net.RawRows.bind=bind
    base_pair=energies["LatentTerms"]
    class PairDefinedDomain(base_pair):
        """Only totalize all-clamped zero terms; preserve base math everywhere else."""
        def forward(self,z,x,cos_sin):
            pins,A,rhs=net.unpack(x)
            A=A.to(z)
            counts=(A@pins[...,1:]).round().long()
            labels=counts[...,0]+3*counts[...,1]+9*rhs.round().long()
            labels=torch.where(counts.sum(-1)==3,0,labels)
            unary,pair=self.table(labels).chunk(2,-1)
            state=self.proj(z)*pins[...,:1]
            grouped=A@state
            cross=.5*(grouped.square()-A@state.square())
            return (grouped*unary+cross*pair).sum((1,2))
    def fresh(model,seed,device):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)  # actual published CPU constructor before any state load
            with patch.object(torch,"load",side_effect=RuntimeError("a scratch constructor opened a checkpoint")):
                obj=scope["new_actor"](model)
        if model=="pairs":
            layer=inner(obj).level.energy
            require(type(layer) is base_pair,"foreign pair scalar")
            layer.__class__=PairDefinedDomain
        obj=obj.to(device=device,dtype=torch.float32)
        d=inner(obj).level.config if model!="strm" else None
        if d is not None:
            require(d.forward_dtype=="float32" and d.explore_k==2 and not d.noisy_solution_init
                    and not d.energy_compile and not d.descent_wrapper_compile
                    and float(d.noise_scale)==.02 and not d.explore_reuse_prefix,"unexpected native EBR settings")
            keep3(obj)
        return obj
    info=dict(public_commit=PUBLIC,manifest_sha=sha(lock),core_files=verified,
              scope="fresh public source only; no native repo training/held arrays or learned weights")
    return SimpleNamespace(net=net,energies=energies,source=info,base_unpack=raw_unpack,base_bind=raw_bind,fresh=fresh)


def inner(model):
    return model.head.model.inner


def keep3(model):
    core=model.head.model
    fn=core._interior_loss
    def last_three(micro_ce,rows,metrics):
        require(len(micro_ce)>=3, "credit window too short for the original three direct microstep labels")
        return fn(micro_ce[-3:],rows,metrics)
    core._interior_loss=last_three


def tens(rt, obj, device, split):
    A,b,P=obj
    require(A.ndim==3 and A.shape[:2]==b.shape and P.shape==(A.shape[0],A.shape[2]),"graph tensor contract")
    a=torch.as_tensor(np.ascontiguousarray(A),dtype=torch.float32,device=device)
    v=torch.as_tensor(np.ascontiguousarray(b),dtype=torch.float32,device=device)
    p=torch.as_tensor(np.ascontiguousarray(P),dtype=torch.long,device=device)
    x=torch.cat((F.one_hot(p+1,3).float(),a.transpose(1,2),v[:,None,:].expand(-1,p.shape[1],-1)),dim=-1)
    return rt.net.tasks.Inputs("xor",split,x,p)


def configure(rt,model,a,n,k,g):
    if a=="strm":
        rt.net.TRAIN_STEPS["strm"]=k
        rt.net.GRADED["strm"]=g
        return
    i=inner(model)
    d=i.config
    require(d is i.level.config and d is model.head.model.config and d.convergence_window<=g<=k,
            "native shared config contract")
    alpha=ARM[a]
    nd=type(d)(**(d.model_dump()|{
        "seq_len":n,"cycles":k,"randomize_min_cycles":k,"reset_cycles_low":k,"reset_cycles_high":k,
        "grad_cycles":g,"step_size":alpha,"step_size_low":alpha*2/3,"step_size_high":alpha*7/6,
    }))
    i.config=i.level.config=model.head.model.config=nd


def prime(model,a,device):
    if a=="strm":
        return 0
    mods=[x for x in inner(model).level.energy.modules() if hasattr(x,"_ensure_verified")]
    targets=[] if device.type=="cpu" else [device.index]
    with torch.random.fork_rng(devices=targets):
        for x in mods:x._ensure_verified(device,torch.float32)
    return len(mods)


def qual_device(label, expected):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if label=="cpu":
        require(not expected, "this CPU smoke is not GPU qualification")
        return torch.device("cpu")
    require(label=="cuda:0" and torch.cuda.is_available(),"requested CUDA launch has no eligible CUDA; no fallback")
    require(torch.cuda.device_count()==1, "use one isolated physical GPU per process via CUDA_VISIBLE_DEVICES")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8",":16:8"),"deterministic CUDA workspace flag")
    d=torch.device("cuda:0")
    torch.cuda.set_device(d)
    if expected:
        require(expected.lower() in torch.cuda.get_device_name(d).lower(),"visible GPU model differs from request")
    a=torch.arange(16,device=d,dtype=torch.float32)
    require(a.is_cuda and a.device==d and float((a*a).sum().cpu())==1240.0,"real CUDA kernel/readback guard")
    return d


def device_meta(d):
    m=dict(device=str(d),torch=str(torch.__version__),numpy=str(np.__version__),threads=torch.get_num_threads(),
          dtype="float32",deterministic=torch.are_deterministic_algorithms_enabled(),tf32=False,python=sys.version.split()[0])
    if d.type=="cuda":
        p=torch.cuda.get_device_properties(d)
        m.update(gpu=p.name,compute_capability=[p.major,p.minor],physical_total_mem=p.total_memory,
                 torch_cuda=str(torch.version.cuda),visibility=os.environ.get("CUDA_VISIBLE_DEVICES"))
    return m


def barrier(d):
    if d.type=="cuda":torch.cuda.synchronize(d)


def rng_capture(d):
    return (torch.random.get_rng_state().clone(), torch.cuda.get_rng_state(d).clone() if d.type=="cuda" else None)


def rng_restore(state,d):
    torch.random.set_rng_state(state[0].cpu())
    if d.type=="cuda":
        require(state[1] is not None,"missing selected CUDA RNG state")
        torch.cuda.set_rng_state(state[1].cpu(),d)


def seed_for(d,key):
    torch.random.default_generator.manual_seed(key)
    if d.type=="cuda":
        with torch.cuda.device(d):
            torch.cuda.manual_seed(key)


def matrix_rank_pattern(vertices,n):
    # Fixed-family rank check for data generation, never a predictor or a generic input interface.
    require(n in ACT and len(vertices) in ACT[n], "outside registered toy geometries")
    rows=[sum(1<<int(i) for i in v) for v in vertices]
    basis={}
    for r in rows:
        while r:
            bit=r.bit_length()-1
            if bit in basis:r^=basis[bit]
            else:
                basis[bit]=r
                break
    return len(basis)


def banks(n,seed,smoke_count=None):
    require(n in ACT and seed in (191225,191226),"unregistered synthetic bank")
    universe=np.asarray(list(itertools.combinations(range(n),3)),dtype=np.int16)
    old=set()
    out={}; receipt={}
    for role_index,(role,card) in enumerate((("train",TRAIN_N),("dev",DEV_N))):
        out[role]={}; receipt[role]={}
        for j,m in enumerate(ACT[n]):
            k=card[j] if smoke_count is None else smoke_count
            g=np.random.default_rng(np.random.SeedSequence([seed,n,m,role_index,225260]))
            rows=[]
            rejects=0
            while len(rows)<k:
                require(rejects<10*k,"fixed sample rejection bound")
                vi=np.sort(g.choice(len(universe),m,replace=False))
                vv=universe[vi]
                names=g.choice(AMBIENT,n,replace=False)
                coords=names[vv]
                named=tuple(sorted(tuple(sorted(int(v) for v in x)) for x in coords))
                ident=(n,m,named)
                if ident in old or matrix_rank_pattern(vv,n)!=n:
                    rejects+=1
                    continue
                old.add(ident)
                y=np.zeros(AMBIENT,dtype=np.int8)
                y[names]=g.integers(0,2,size=n,dtype=np.int8)
                p=np.zeros((3,AMBIENT),dtype=np.int8)
                p[:,names]=-1            # every absent/inert position was observed to be zero
                pin_order=g.permutation(names)
                for regime,count in enumerate(VIEWS[n]):
                    at=pin_order[:count]
                    p[regime,at]=y[at]
                A=np.zeros((m,AMBIENT),dtype=np.uint8)
                A[np.arange(m)[:,None],coords]=1
                b=(y[coords].sum(1)%2).astype(np.int8)
                order=g.permutation(m)
                rows.append((A[order],b[order],p,y))
            z=tuple(np.stack(v) for v in zip(*rows,strict=True))
            A,b,p,y=z
            touched=A.any(1)
            require((touched.sum(1)==n).all() and (A.sum(2)==3).all()
                    and np.all(p>=-1) and np.all(p<=1),"false rows/ambient width")
            require(np.array_equal((p<0).sum(2),np.broadcast_to([n-v for v in VIEWS[n]],(k,3))),
                    "wrong nested view sizes")
            require((p[:,0]>=0).astype("int8").__le__((p[:,1]>=0).astype("int8")).all()
                    and ((p[:,1]<0)|(p[:,2]==p[:,1])).all()
                    and ((p<0)|(p==y[:,None,:])).all(),"invalid nested observation subsets")
            require((y[~touched]==0).all() and (p[np.broadcast_to(~touched[:,None,:],p.shape)]==0).all(),
                    "inert padding provided a hidden target")
            out[role][m]=z
            receipt[role][str(m)]=dict(named_geometries=k,physical_shape=[m,AMBIENT],active_n=n,rank=n,
                 distinct_nested_views=list(VIEWS[n]),inert_known_truth=0,
                 arrays={x:array_hash(v) for x,v in zip(("A","b","known_views","y"),z,strict=True)},
                 rejected_named_or_rank=rejects)
    return out,receipt


def tape(n,seed,horizon,rows,low,high):
    require(horizon%5==0,"exact mixture needs complete 5-update blocks")
    g=np.random.default_rng(np.random.SeedSequence([812260,n,seed]))
    ms=ACT[n]; jobs=[]
    for base in range(0,horizon,5):
        choices=g.permutation([ms[0],ms[1],*[ms[2]]*3])
        views=g.permutation([0]*20+[1]*14+[2]*6).reshape(5,8)
        for t,m in enumerate(choices):
            k=int(g.integers(low,high+1))
            ix=g.choice(len(rows[int(m)][0]),8,replace=False)
            jobs.append((int(m),k,int(g.integers(1<<63)),tuple(int(x) for x in ix),tuple(int(x) for x in views[t])))
    return jobs


def choose_views(data,idx,regimes):
    A,b,p,y=data
    I,V=np.asarray(idx),np.asarray(regimes)
    require(p.ndim==3 and p.shape[1]==3 and I.shape==V.shape and np.isin(V,(0,1,2)).all(),
            "a known-pin presentation is not an allowed nested view")
    require(len(set(I.tolist()))==len(I),"within-batch unique named geometries")
    return (A[I],b[I],p[I,V],y[I])


def cast_to(o,d):
    if torch.is_tensor(o):return o.detach().to(d).clone()
    if isinstance(o,dict):return {k:cast_to(v,d) for k,v in o.items()}
    if isinstance(o,list):return [cast_to(v,d) for v in o]
    if isinstance(o,tuple):return tuple(cast_to(v,d) for v in o)
    return copy.deepcopy(o)


def payload(m,o,a,d):
    return dict(model=cast_to(m.state_dict(),"cpu"),adam=cast_to(o.state_dict(),"cpu"),
                sxm=cast_to(inner(m).explore_state_dict(),"cpu") if a!="strm" else None,
                rng=rng_capture(d))


def restore(m,o,a,d,z):
    m.load_state_dict(z["model"],strict=True)
    o.load_state_dict(z["adam"])
    if a!="strm":
        inner(m).load_explore_state_dict(cast_to(z["sxm"],d))
    rng_restore(z["rng"],d)


def exact(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a) is type(b) and len(a)==len(b) and all(exact(i,j)for i,j in zip(a,b,strict=True))
    return a==b


def state_hash(m):
    j=hashlib.sha256()
    for name,x in sorted(m.state_dict().items()):
        v=x.detach().cpu().contiguous().numpy()
        j.update(name.encode()+b"\0"+array_hash(v).encode())
    return j.hexdigest()


def json_bytes(v):
    return json.dumps(v,indent=2,sort_keys=True,allow_nan=False).encode()+b"\n"


def atomic(f,v,binary=False):
    tmp=f.with_name("."+f.name+f".{os.getpid()}.part")
    with tmp.open("xb") as w:
        if binary:torch.save(v,w)
        else:w.write(json_bytes(v))
        w.flush()
        os.fsync(w.fileno())
    os.replace(tmp,f)


def lr(a,j,horizon,mul):
    return LR[a] * mul * (.2 + .4*(1+math.cos(math.pi*j/horizon)))


class ReplayCheck(RuntimeError):
    def __init__(self, report, fixture):
        super().__init__("native SXM winner replay changed under batching; no optimizer update taken")
        self.report,self.fixture=report,fixture


def observe_replay(rt, model, records):
    i=inner(model)
    go=i.rollout
    def track(z,batch,plan,*,noise=None,resume_window_start=None):
        first=[]
        def save_first(mod,args,res):
            if not first:first.append(res.detach())
        with i.level.register_forward_hook(save_first):
            out=go(z,batch,plan,noise=noise,resume_window_start=resume_window_start)
        require(len(records)<2 and len(first)==1,"missing physical first update or extra native rollout")
        with torch.no_grad():first_logit=i.decode(first[0])
        records.append((z.detach(),batch,plan,noise,out[0].detach(),out[1].detach(),first[0],first_logit))
        return out
    return patch.object(i,"rollout",track)


@torch.no_grad()
def replay_check(rt, records):
    require(len(records)==2,"missing original candidate/replay calls")
    initial,b0,p0,no0,e0,l0,h0,g0=records[0]
    picked,b1,p1,no1,e1,l1,h1,g1=records[1]
    B=len(picked); r=torch.arange(B,device=picked.device)
    require(len(initial)==2*B and len(l0)==2*B and len(l1)==B,"not genuine B2× plus B1× replay")
    labels=b0["labels"]
    cells=labels!=-100
    L=rt.net.vendor.stablemax_cross_entropy(l0,labels,valid_mask=cells)
    losses=(L.sum(-1)/cells.sum(-1).clamp_min(1)).to(torch.float32).view(2,B)
    w=losses.min(0).indices
    def take(x):return x.view(2,B,*x.shape[1:])[w,r]
    require(torch.equal(take(initial),picked),"native selected initial states are not exact")
    require(all(torch.equal(take(z),b1[k]) for k,z in b0.items()),"native selected input/label tape changed")
    require((no0 is None)==(no1 is None),"native noise presence drift")
    if no0 is not None:
        require(len(no0)==len(no1) and torch.equal(take(torch.stack(no0,dim=1)),torch.stack(no1,dim=1)),
                "native replay FP32 noise tape changed")
    for name in ("step_size","noise_scale","row_cycles"):
        v0,v1=getattr(p0,name),getattr(p1,name)
        if v0 is None or v1 is None:require(v0 is v1,"native plan schedule presence drift")
        else:require(torch.equal(take(v0),v1),"native selected plan values changed")
    le,ee=take(l0),take(e0)
    he,ge=take(h0),take(g0)
    # First-step check is a dimensionless engineering tolerance, not a late-depth equality demand.
    state_tau=1e-5+1e-3*torch.maximum(he.abs(),h1.abs())
    early_ge,early_g1=ge[...,1]-ge[...,0],g1[...,1]-g1[...,0]
    early_tau=1e-5+1e-3*torch.maximum(early_ge.abs(),early_g1.abs())
    early_bad=int(((early_ge-early_g1).abs()>early_tau).sum())
    early_state_bad=int(((he-h1).abs()>state_tau).sum())
    early_rob=(torch.minimum(early_ge.abs(),early_g1.abs())>4*early_tau)
    early_sign_bad=int((early_rob & ((early_ge>0)!=(early_g1>0))).sum())
    finite=all(bool(torch.isfinite(q).all()) for q in (he,h1,ge,g1,le,l1,ee,e1,losses))
    bit_mismatch=int((le.argmax(-1)!=l1.argmax(-1)).sum().item())
    late0,late1=le[...,1]-le[...,0],l1[...,1]-l1[...,0]
    late_margin_floor=1e-6+.01*float(late0.abs().median())
    robust=(torch.minimum(late0.abs(),late1.abs())>late_margin_floor)
    report=dict(winner=[int(q)for q in w.cpu().tolist()],tied_losses=int((losses[0]==losses[1]).sum()),
                finite=finite,first_state_max_abs=float((he-h1).abs().max()),
                first_margin_max_abs=float((early_ge-early_g1).abs().max()),
                first_margin_bad=early_bad,first_state_bad=early_state_bad,
                first_robust_sign_disagreements=early_sign_bad,
                first_scaled_bound="abs Δ <= 1e-5 + 0.001 max(abs before,abs after)",
                benchmark_eligible_early=finite and early_bad==early_state_bad==early_sign_bad==0,
                late_robust_margin_floor=late_margin_floor,late_robust_opportunities=int(robust.sum()),
                late_robust_sign_disagreements=int((robust&((late0>0)!=(late1>0))).sum()),
                exact_start_and_plan=True,exact_noise_replay=True,
                endpoint_state_max_abs=float((ee-e1).abs().max()),logit_max_abs=float((le-l1).abs().max()),
                exact_endpoint_states=torch.equal(ee,e1),exact_logits=torch.equal(le,l1),
                stablemax_candidate_losses=losses.cpu().tolist(),argmax_disagreements=bit_mismatch,
                dtype=str(l1.dtype),device=str(l1.device),candidate_and_replay_batch=[2*B,B])
    return report,(le,l1,ee,e1,ge,g1)


def train_update(rt,m,o,a,device,data,idx,k,grad,seed,rate,watch,fail_dir=None,update=None,replay_policy="benchmark"):
    A,b,p,y=data
    I=np.asarray(idx)
    n_count=A.any(1).sum(1)
    actual_n=int(n_count[0])
    require(len(I)>0 and A.shape[-1]==AMBIENT and actual_n in ACT and (n_count==actual_n).all()
            and A.shape[1] in ACT[actual_n],"active or physical ambient training shape unregistered")
    x=tens(rt,(A[I],b[I],p[I]),device,"train")
    z=torch.as_tensor(y[I].copy(),dtype=torch.long,device=device)
    batch=x.batch(torch.arange(len(I),device=device))
    require(batch.inputs.features.device==device and batch.ix.device==device and z.device==device
            and batch.inputs.features.shape[-1]==3+2*A.shape[1],"physical tensors are not native graph dimensions")
    seed_for(device,seed)
    configure(rt,m,a,A.shape[-1],k,grad)
    m.train()
    o.param_groups[0]["lr"]=rate
    o.zero_grad(set_to_none=True)
    buf=[]
    def hook(layer,args,output):
        buf.append((int(args[0].shape[0]),bool(torch.is_grad_enabled()),str(args[0].device),str(args[0].dtype)))
    hand=(m.block if a=="strm" else inner(m).level).register_forward_hook(hook) if watch else None
    barrier(device)
    t0,wall0=time.process_time(),time.perf_counter()
    replay=None
    try:
        if a!="strm" and (watch or device.type=="cuda"):
            records=[]
            with observe_replay(rt,m,records):
                loss=m.loss(batch,z)
            try:
                replay,(left,right,zl,zr,early_left,early_right)=replay_check(rt,records)
            except ValueError as ex:
                if fail_dir is not None:
                    ff=fail_dir/f"HALT-native-candidate-tape-{a}-{update}.npz"
                    snap={f"call_{j}_logits": v[5].cpu().numpy() for j,v in enumerate(records)}
                    with ff.open("xb")as q:np.savez_compressed(q,A=A[I],b=b[I],known=p[I],truth=y[I],indices=I,**snap)
                    atomic(ff.with_suffix(".json"),dict(actor=a,update=update,draw_seed=seed,shape=list(A[I].shape),
                         device=str(device),dtype="float32",reason=str(ex),fixture_sha=sha(ff),optimizer_updated=False))
                raise
            bb0=left.argmax(-1).cpu().numpy()
            bb1=right.argmax(-1).cpu().numpy()
            w0=np.where(p[I]<0,bb0,p[I]).astype(np.int16)
            w1=np.where(p[I]<0,bb1,p[I]).astype(np.int16)
            ok=lambda w:(((A[I].astype(np.int16)*w[:,None]).sum(2)%2)==b[I]).all(1)
            g0,g1=ok(w0),ok(w1)
            replay.update(actor=a,physical_shape=[A.shape[1],A.shape[-1]],K=k,grad=grad,draw_rng=seed,
                          opt_update=update,replay_policy=replay_policy,late_witness_disagreements=int((g0!=g1).sum()),
                          late_witness_counts=[int(g0.sum()),int(g1.sum())])
            bad=(not replay["benchmark_eligible_early"]
                 or (replay_policy=="historical-exact" and not (replay["exact_endpoint_states"] and replay["exact_logits"])))
            if bad:
                if fail_dir is not None:
                    ff=fail_dir/f"HALT-winner-replay-{a}-{update}.npz"
                    with ff.open("xb")as q:
                        np.savez_compressed(q,A=A[I],b=b[I],known=p[I],truth=y[I],indices=I,
                            expected_selected_logits=left.cpu().numpy(),actual_replay_logits=right.cpu().numpy(),
                            expected_selected_state=zl.cpu().numpy(),actual_replay_state=zr.cpu().numpy(),
                            expected_first_logits=early_left.cpu().numpy(),actual_first_logits=early_right.cpu().numpy(),
                            expected_bits=bb0,actual_bits=bb1)
                    atomic(ff.with_suffix(".json"),replay|{"fixture_sha":sha(ff),"optimizer_updated":False})
                raise ReplayCheck(replay,(left,right,zl,zr))
        else:
            loss=m.loss(batch,z)
        require(loss.dtype in (torch.float32,torch.float64) and bool(torch.isfinite(loss)), "bad native loss")
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        o.step()
    finally:
        if hand:hand.remove()
    barrier(device)
    clocks=(time.process_time()-t0,time.perf_counter()-wall0)
    if watch:
        row=lambda n,g:(n,g,str(device),"torch.float32")
        native=([row(2*len(I),False)]*k if a!="strm" else [])+[row(len(I),False)]*(k-grad)+[row(len(I),True)]*grad
        require(native==buf,f"native calls/count/precision differ expected {a} K{k} G{grad}")
        require(float(gn)>0.0,"one controlled train update has zero gradient")
    require(all(v.device==device and (not v.is_floating_point() or v.dtype==torch.float32)
                for v in m.state_dict().values()),"model changed device/FP32 precision")
    return dict(loss=float(loss.detach().cpu()),grad_norm=float(gn.cpu()),calls=buf,
                labels=int((p[I]<0).sum()),cpu_s=clocks[0],wall_s=clocks[1],replay=replay,loss_dtype=str(loss.dtype))


def old_codec(rt):
    A=np.zeros((2,6,16),np.uint8)
    for k in range(6):A[:,k,[k,6+k,12+k%4]]=1
    b=np.tile(np.arange(6,dtype=np.int8)%2,(2,1))
    p=np.zeros((2,16),np.int8);p[:,:6]=-1
    a=rt.net.graph_tensors({"A":A,"b":b,"known":p},"train")
    q=tens(rt,(A,b,p),torch.device("cpu"),"train")
    require(torch.equal(q.features,a.features) and torch.equal(q.pins,a.pins)
            and all(torch.equal(x,y) for x,y in zip(rt.base_unpack(a.features),rt.net.unpack(q.features),strict=True)),
            "new codec is not exact on published size")
    model=rt.fresh("attention",11,torch.device("cpu"))
    e=inner(model).embed_tokens
    u=rt.base_bind(e,a.batch(torch.arange(2)))
    f=e(u).detach().clone()
    v=e.bind(q.batch(torch.arange(2)))
    require(torch.equal(u,v) and torch.equal(f,e(v)),"movable raw token binder changed CPU behavior")
    return "exact old n16 x m6 tensors/indices/readback"


def pair_defined(rt):
    d=torch.device("cpu")
    layer=inner(rt.fresh("pairs",11,d)).level.energy.double()
    prior=rt.energies["LatentTerms"]("raw").double()
    prior.load_state_dict(layer.state_dict(),strict=True)
    A=np.zeros((1,6,16),np.uint8);A[0,:,:3]=1
    exact_cases=fully=0
    for v,zr in itertools.product(itertools.product((-1,0,1),repeat=3),(0,1)):
        p=np.zeros((1,16),np.int8);p[0,:3]=v
        x=tens(rt,(A,np.full((1,6),zr,np.int8),p),d,"train").features.double()
        z=torch.linspace(-.9,1.3,16*32,dtype=torch.float64).view(1,16,32).requires_grad_()
        zz=z.detach().clone().requires_grad_()
        e=layer(z,x,None)
        gr=torch.autograd.grad(e.sum(),(z,*layer.parameters()))
        if min(v)>=0:
            fully+=1
            require(torch.count_nonzero(e)==0 and all(torch.count_nonzero(u)==0 for u in gr),
                    "fully observed term does not have exact zero force")
        original_index=v.count(0)+3*v.count(1)+9*zr
        if original_index>=18:
            require(v==(1,1,1) and zr==1,"unexpected changed context")
            continue
        r=prior(zz,x,None)
        g0=torch.autograd.grad(r.sum(),(zz,*prior.parameters()))
        require(torch.equal(r,e) and exact(gr,g0),"new pair code changed the defined native energy/forces")
        exact_cases+=1
    require(exact_cases==53 and fully==16,"wrong complete Pair domain")
    return dict(native_defined_exact_energy_and_gradients=53,all_observed_exact_zero=16)


@torch.no_grad()
def positive_pulse(rt,model,a,device,rows):
    A,b,P=rows[0][:2],rows[1][:2],rows[2][:2,1]
    bx=b.copy()
    bx[:,0]^=1
    configure(rt,model,a,A.shape[-1],8,8)
    model.eval()
    B=len(A)
    z=torch.randn((B,A.shape[-1],32),generator=torch.Generator().manual_seed(51277),dtype=torch.float32).to(device)
    def one(rhs):
        q=tens(rt,(A,rhs,P),device,"dev").batch(torch.arange(B,device=device))
        if a=="strm":return model(q,1)[0]
        ii=inner(model)
        tok=ii.embed_tokens.bind(q)
        pl=rt.net.vendor.SegmentPlan(cycles=1,noise_scale=z.new_tensor(0.))
        return ii.rollout(z,{"inputs":tok},pl,noise=[torch.zeros_like(z)])[1]
    ref,edited=one(b),one(bx)
    require(torch.isfinite(ref).all() and torch.isfinite(edited).all(),"nonfinite source positive fixture")
    margins0,margins1=(v[...,1]-v[...,0] for v in (ref,edited))
    moving=float((margins0-margins1).abs().max())
    require(moving>1e-5, "a literal one-equation field edit did not move any first-step output margin")
    return dict(ambient=A.shape[-1],active_n=int(A[0].any(0).sum()),m=A.shape[1],physical_K=1,fixed_starts=True,
                maximum_logit_margin_response=moving,sign_changes=int(((margins0>0)!=(margins1>0)).sum()),
                this_is_not_a_witness_accuracy_claim=True)


def smoke(rt,args,d):
    if args.out.exists():
        require(args.out.is_dir() and not any(args.out.iterdir()),"new smoke output directory required")
    else:args.out.mkdir(parents=True)
    auth={"scope":"source/optimizer smoke only; no model efficacy estimate or held",
          "codec":old_codec(rt),"pair":pair_defined(rt) if args.actor in (None,"pairs") else {"skipped_for_unrelated_actor":args.actor},"device":device_meta(d),"sources":rt.source,
          "runner_sha":sha(Path(__file__)),"replay_policy":args.replay_policy,"passed":[]}
    for n in (args.n,):
        split,bank=banks(n,191225,8)
        src=split["train"]
        shape0,shape1=ACT[n][0],ACT[n][2]
        qidx=tuple(range(8)); v0=(0,1,2,0,1,0,2,0); v1=(1,0,2,0,1,0,1,0)
        first_data=choose_views(src[shape0],qidx,v0); next_data=choose_views(src[shape1],qidx[::-1],v1)
        for a in ((args.actor,) if args.actor else MODELS):
            m=rt.fresh(a,11,d); count=prime(m,a,d)
            fresh_fp=state_hash(m)
            opt=torch.optim.AdamW(m.parameters(),lr=LR[a],weight_decay=.01)
            require(not opt.state_dict()["state"],"new optimizer was not empty")
            q0=train_update(rt,m,opt,a,d,first_data,qidx,28,8,701108+shape0,lr(a,0,1280,1),True,args.out,1,args.replay_policy)
            cp=args.out/f"smoke-{a}-n{n}-one.pt"
            atomic(cp,payload(m,opt,a,d),True)
            q1=train_update(rt,m,opt,a,d,next_data,qidx,32,8,990+shape1,lr(a,1,1280,1),True,args.out,2,args.replay_policy)
            after=payload(m,opt,a,d)
            m2=rt.fresh(a,11,d); count2=prime(m2,a,d)
            require(fresh_fp==state_hash(m2) and count==count2,"literal initial state mismatch")
            o2=torch.optim.AdamW(m2.parameters(),lr=LR[a],weight_decay=.01)
            restore(m2,o2,a,d,torch.load(cp,map_location="cpu",weights_only=True))
            q2=train_update(rt,m2,o2,a,d,next_data,qidx,32,8,990+shape1,lr(a,1,1280,1),True,args.out,2,args.replay_policy)
            require(exact(after,payload(m2,o2,a,d)) and all(q1[k]==q2[k] for k in ("loss","grad_norm","calls","labels","replay","loss_dtype")),
                    "restored FP32 parameter/AdamW/SXM/RNG or native calls differ from contiguous update")
            require(fresh_fp!=state_hash(m),"native updates never changed parameters")
            got=dict(actor=a,n=n,ambient=AMBIENT,m_then=[shape0,shape1],batch=8,last_grad=8,nested_views=list(VIEWS[n]),
                     update1_K=28,update2_K=32,losses=[q0["loss"],q1["loss"]],
                     cpu_s=[q0["cpu_s"],q1["cpu_s"],q2["cpu_s"]],initial=fresh_fp,after2=state_hash(m),
                     positive_fixture=positive_pulse(rt,m,a,d,src[shape0]),
                     disk_checkpoint_sha=sha(cp),calls_phi=[len(q0["calls"]),len(q1["calls"])],
                     positive_gradients=[q0["grad_norm"],q1["grad_norm"]],native_loss_dtypes=[q0["loss_dtype"],q1["loss_dtype"]],native_candidate_replay=[q0["replay"],q1["replay"]],
                     primed_modules=count,exact_resume=True,
                     train_only_hashes=[bank["train"][str(v)]["arrays"] for v in (shape0,shape1)])
            auth["passed"].append(got)
            print("native device actual fresh train+resume",str(d),a,"n/m","%d/%d→%d"%(n,shape0,shape1),
                  "calls",got["calls_phi"],"loss",got["losses"],"exact=True",flush=True)
    dest=args.out/(("CPU" if d.type=="cpu" else "CUDA")+"-NATIVE-SMOKE.json")
    atomic(dest,auth)
    print("verified source/native smoke",str(d),sha(dest),"GPU-qualified this device" if d.type=="cuda" else "not CUDA qualification",flush=True)


def fit(rt,args,d):
    require(args.actor in MODELS and args.n in ACT and args.seed in (11,29,53),"fit identity")
    require(args.device_proof is not None and args.device_proof.is_file(),"explicit exact same-device split qualification receipt required")
    eligibility=json.loads(args.device_proof.read_bytes())
    require(eligibility["device"]==device_meta(d) and eligibility["sources"]==rt.source
            and eligibility["replay_policy"]==args.replay_policy and eligibility["runner_sha"]==sha(Path(__file__))
            and args.n in {int(x["n"]) for x in eligibility["passed"] if x["actor"]==args.actor
                 and x["batch"]==8 and x["exact_resume"] and x["positive_fixture"]["physical_K"]==1},
            "this release/physical device/actor was not qualified with the full B8/B16 native layout")
    require(args.until in STEPS and args.horizon==1280 and args.n in ACT
            and 8<=args.grad<=args.k_low<=args.k_high<=64 and args.lr_scale in (0.25,1.0),"invalid prelocked budget")
    R,bank=banks(args.n,args.bank_seed)
    jobs=tape(args.n,args.seed,args.horizon,R["train"],args.k_low,args.k_high)
    plan=dict(plan=PLAN,source=rt.source,runner_sha=sha(Path(__file__)),actor=args.actor,
              n=args.n,ambient=AMBIENT,seed=args.seed,bank_seed=args.bank_seed,bank=bank,device=device_meta(d),B=8,
              physical_m_mix=[1,1,3],nested_view_mix=[20,14,6],nested_observed_pins=list(VIEWS[args.n]),
              derived_public_data_only=True,EVAL_ALPHA=EVAL_ALPHA,train_monitor_per_m=TRAIN_MONITOR_N,
              horizon=args.horizon,train_K=[args.k_low,args.k_high],G=args.grad,lr_scale=args.lr_scale,
              replay_policy=args.replay_policy,device_proof_sha=sha(args.device_proof),
              deterministic_scope="same release, precision, backend, process device and tape",
              exact_train_tape_sha=h(json_bytes(jobs)),
              candidate_budget=dict(attention=2,pairs=2,strm=1),separate_DEV=True,held=False)
    args.out.mkdir(parents=True,exist_ok=True)
    from contextlib import contextmanager
    @contextmanager
    def owned_run():
        import fcntl
        with (args.out/"single-writer.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield
    with owned_run():
        f=args.out/"PRELOCK.json"
        if f.exists():require(json.loads(f.read_bytes())==plan,"resume belongs to another device/data/recipe")
        else:atomic(f,plan)
        model=rt.fresh(args.actor,args.seed,d); primed=prime(model,args.actor,d)
        optim=torch.optim.AdamW(model.parameters(),lr=LR[args.actor]*args.lr_scale,weight_decay=.01)
        start=0; cpu=0.;wall=0.;aux=0;calls=0;steps=0; counts={m:0 for m in ACT[args.n]}; known_counts=[0,0,0]; first={}
        replay_totals=dict(audited_updates=0,late_state_nonexact=0,late_logit_nonexact=0,
           max_late_state_abs=0.,max_late_logit_abs=0.,robust_late_sign_denominator=0,
           robust_late_sign_differences=0,late_witness_differences=0,first_late_drift=None)
        resume=args.out/"resume.pt"
        if resume.exists():
            q=torch.load(resume,map_location="cpu",weights_only=True)
            require(q["prelock_sha"]==sha(f),"wrong scratch resume lock")
            restore(model,optim,args.actor,d,q["state"])
            require(q["state_sha"]==state_hash(model),"bad resume state")
            start,cpu,wall,aux,calls,steps,counts,known_counts,first,replay_totals=(q["progress"][k]for k in
                ("opt_updates","cpu_s","active_wall_s","labels","module_invocations","board_updates","m_counts","known_view_counts","first","replay_totals"))
            require(start%8==0,"not a full tape checkpoint")
            if start in STEPS and not (args.out/f"age-{start}.pt").exists():
                atomic(args.out/f"age-{start}.pt",q,True)
        else:
            require(not optim.state_dict()["state"],"scratch optimizer already initialized")
            atomic(args.out/"ORIGIN.json",dict(source_public_init_only=True,learned_parent=None,
                   initial_fingerprint=state_hash(model),primed_vendor_modules=primed,device=device_meta(d)))
        require(start<=args.until,"requested horizon predates the last atomic age")
        if d.type=="cuda":torch.cuda.reset_peak_memory_stats(d)
        for j in range(start,args.until):
            m,k,key,ix,views=jobs[j]; watch=m not in first
            batch0=choose_views(R["train"][m],ix,views)
            q=train_update(rt,model,optim,args.actor,d,batch0,tuple(range(8)),k,args.grad,key,
                           lr(args.actor,j,args.horizon,args.lr_scale),watch,args.out,j+1,args.replay_policy)
            counts[m]+=1; cpu+=q["cpu_s"];wall+=q["wall_s"];aux+=q["labels"]
            for v0 in views:known_counts[v0]+=1
            calls+=k*(1 if args.actor=="strm" else 2);steps+=8*k*(1 if args.actor=="strm" else 3)
            if watch:first[m]=dict(K=k,labels=q["labels"],observer=q["calls"],minibatch=8,replay=q["replay"])
            rep=q["replay"]
            if rep is not None:
                drift=not (rep["exact_endpoint_states"] and rep["exact_logits"])
                replay_totals["audited_updates"]+=1
                replay_totals["late_state_nonexact"]+=int(not rep["exact_endpoint_states"])
                replay_totals["late_logit_nonexact"]+=int(not rep["exact_logits"])
                replay_totals["max_late_state_abs"]=max(replay_totals["max_late_state_abs"],rep["endpoint_state_max_abs"])
                replay_totals["max_late_logit_abs"]=max(replay_totals["max_late_logit_abs"],rep["logit_max_abs"])
                replay_totals["robust_late_sign_denominator"]+=rep["late_robust_opportunities"]
                replay_totals["robust_late_sign_differences"]+=rep["late_robust_sign_disagreements"]
                replay_totals["late_witness_differences"]+=rep["late_witness_disagreements"]
                if drift and replay_totals["first_late_drift"] is None:replay_totals["first_late_drift"]=rep
            j1=j+1
            if j1%8!=0:continue
            mem=dict(alloc=torch.cuda.max_memory_allocated(d),reserved=torch.cuda.max_memory_reserved(d)) if d.type=="cuda" else None
            v=dict(opt_updates=j1,cpu_s=cpu,active_wall_s=wall,labels=aux,module_invocations=calls,board_updates=steps,
                   m_counts=counts,known_view_counts=known_counts,first=first,loss=q["loss"],native_loss_dtype=q["loss_dtype"],grad_norm=q["grad_norm"],
                   device_memory_peak_segment=mem,replay_totals=replay_totals)
            q=dict(prelock_sha=sha(f),progress=v,state=payload(model,optim,args.actor,d),state_sha=state_hash(model))
            atomic(resume,q,True)
            if j1 in STEPS:
                atomic(args.out/f"age-{j1}.pt",q,True)
                print("sealed true native age",j1,args.actor,args.n,args.seed,dict(m=counts,wall_s=wall,loss=v["loss"],device=str(d)),flush=True)
            atomic(args.out/"PROGRESS.json",v)
        require(start==args.until or j1==args.until,"incomplete native stage")
        receipt=dict(prelock_sha=sha(f),device=device_meta(d),opt_updates=args.until,
                     reached_checkpoints={f"age-{e}.pt":sha(args.out/f"age-{e}.pt")for e in STEPS if e<=args.until},
                     held_opened=False,trained=True)
        atomic(args.out/f"COMPLETED-{args.until}.json",receipt)


def infer_native(rt,m,a,d,triplet,seed,horizon=MAX_K):
    # This boundary deliberately receives no gold labels or incidence-derived truth values.
    A,b,P=triplet
    caps=tuple(x for x in EVAL if x<=horizon)
    require(caps and caps[-1]==horizon,"registered DEV capture horizon")
    m.eval();out=[];hw=0
    for j in range(0,len(A),8):
        s=slice(j,j+8);x=tens(rt,(A[s],b[s],P[s]),d,"dev")
        B=len(A[s]);bt=x.batch(torch.arange(B,device=d));hits=set(caps);at={};tick=0
        with torch.no_grad():
            if a=="strm":
                now=None
                def see(mod,_in,res):
                    nonlocal tick,now
                    z=res[0];prev=m.start.expand_as(z) if now is None else now
                    now=prev+m.rates[None,None]*(z-prev);tick+=1
                    if tick in hits:at[tick]=now
                dec=lambda v:m.read(rt.net.vendor.rms_norm(v[...,m.width//2:],1e-5))
                layer=m.block
                go=lambda:m(bt,horizon)[0]
            else:
                i=inner(m);cfg=i.level.config
                require(cfg is i.config and cfg.step_size==EVAL_ALPHA[a],"wrong native eval alpha")
                tok=i.embed_tokens.bind(bt)
                z=torch.randn((B,P.shape[1],32),device=d,dtype=torch.float32,generator=torch.Generator(device=d).manual_seed(
                    int(np.random.SeedSequence([seed,612222,A.shape[1],j]).generate_state(1,dtype=np.uint64)[0])))
                plan=rt.net.vendor.SegmentPlan(cycles=horizon,noise_scale=z.new_tensor(0.))
                def see(mod,_in,res):
                    nonlocal tick
                    tick+=1
                    if tick in hits:at[tick]=res
                dec=i.decode
                layer=i.level
                go=lambda:i.rollout(z,{"inputs":tok},plan,noise=[torch.zeros_like(z)]*horizon)[1]
            with layer.register_forward_hook(see):
                edge=go()
            logit=torch.stack([dec(at[k]) for k in caps],1)
            require(tick==horizon and torch.equal(edge,logit[:,-1]) and torch.isfinite(logit).all(),
                    "DEV capture is not one physical native path")
            p=bt.pins[:,None,:]
            pred=torch.where(p>=0,p,logit.argmax(-1)).byte().cpu().numpy()
            out.append(pred);hw+=tick
    return np.concatenate(out),caps,hw


def grade(rt,args,d):
    info=json.loads((args.out/"PRELOCK.json").read_bytes())
    require(info["source"]==rt.source and info["device"]==device_meta(d) and info["runner_sha"]==sha(Path(__file__))
            and args.until in STEPS,"grade source/branch/device is not the frozen training prelock")
    a=info["actor"]; seed=info["seed"];n=info["n"]
    data,di=banks(n,info["bank_seed"])
    require(di==info["bank"],"regenerated synthetic bank is not the prelocked role")
    cp=args.out/f"age-{args.until}.pt"
    q=torch.load(cp,map_location="cpu",weights_only=True)
    require(q["prelock_sha"]==sha(args.out/"PRELOCK.json") and q["progress"]["opt_updates"]==args.until,"bad grade checkpoint")
    m=rt.fresh(a,seed,d);m.load_state_dict(q["state"]["model"],strict=True)
    require(state_hash(m)==q["state_sha"],"grade tensor hash")
    configure(rt,m,a,AMBIENT,info["train_K"][1],info["G"])
    if a!="strm":
        inner(m).config.step_size=EVAL_ALPHA[a]
        require(inner(m).level.config.step_size==EVAL_ALPHA[a],"native eval alpha not installed")
    for role in (("dev","train") if args.panel=="both" else (args.panel,)):
        out= args.out/f"{role.upper()}-finite-age{args.until}.json"
        require(not out.exists(),"would overwrite a protected grade")
        ret={}
        for mm,(A,b,pv,y) in data[role].items():
            if role=="train":
                rng=np.random.default_rng(np.random.SeedSequence([info["bank_seed"],n,mm,691117]))
                ix=np.sort(rng.choice(len(b),TRAIN_MONITOR_N,replace=False))
            else:
                ix=np.arange(len(b))
            ret[mm]={}
            for v,n_pins in enumerate(VIEWS[n]):
                P=pv[ix,v]
                h0=128 if role=="dev" else 64
                t0=time.perf_counter()
                z,caps,steps=infer_native(rt,m,a,d,(A[ix],b[ix],P),seed,horizon=h0)
                free=P<0
                good=(np.einsum("qmn,qkn->qkm",A[ix].astype(np.int16),z.astype(np.int16),dtype=np.int16)%2)==b[ix,None,:]
                require(np.array_equal(good.all(-1),(z==y[ix,None,:]).all(-1)),"raw ternary witness vs unique reference")
                raw=args.out/f"{role.upper()}-age{args.until}-n{n}-m{mm}-pins{n_pins}.npz"
                with raw.open("xb")as f:
                    np.savez_compressed(f,bits=np.packbits(z,axis=-1,bitorder="little"),caps=np.asarray(caps),
                                        ids=ix,ambient=AMBIENT)
                bit=((z==y[ix,None,:])&free[:,None]).sum(axis=(0,2))
                ret[mm][n_pins]=dict(n_geometries=int(len(ix)),full=good.all(-1).sum(0).tolist(),
                     clauses=good.sum(axis=(0,2)).tolist(),clause_denom=mm*len(ix),
                     correct_free_bits=bit.tolist(),free_bit_denom=int(free.sum()),
                     physical_module_calls=steps,raw_sha=sha(raw),checkpoint=sha(cp),
                     grade_wall_s=time.perf_counter()-t0,paired_evaluation_starts_same_across_nested_views=True)
                print(role.upper(),a,n,mm,n_pins,"pins",args.until,ret[mm][n_pins]["full"],"/",len(ix),flush=True)
        atomic(out,dict(caps=list(caps),stages=ret,pins_are_nested_not_independent=True,
                role="exact separate DEV geometries" if role=="dev" else "fixed predeclared TRAIN subset per m",
                training_checkpoint_sha=sha(cp),device=device_meta(d),prelock_sha=sha(args.out/"PRELOCK.json")))


def main():
    s=argparse.ArgumentParser(description=__doc__)
    s.add_argument("mode",choices=("smoke","fit","grade"))
    s.add_argument("--source-root",required=True,type=Path)
    s.add_argument("--source-manifest",required=True,type=Path)
    s.add_argument("--out",required=True,type=Path)
    s.add_argument("--device",choices=("cpu","cuda:0"),default="cpu")
    s.add_argument("--expected-device")
    s.add_argument("--replay-policy",choices=("benchmark","historical-exact"),default="benchmark",
                   help="benchmark enforces tape/early semantics and logs later differences; historical-exact also gates cross-batch late floats")
    s.add_argument("--device-proof",type=Path,help="native smoke receipt on this exact device and runner; required to fit")
    s.add_argument("--actor",choices=MODELS)
    s.add_argument("--panel",choices=("dev","train","both"),default="both")
    s.add_argument("--seed",type=int,choices=(11,29,53),default=11)
    s.add_argument("--bank-seed",type=int,choices=(191225,191226),default=191225)
    s.add_argument("--n",type=int,choices=(12,24),default=24)
    s.add_argument("--horizon",type=int,choices=(1280,),default=1280)
    s.add_argument("--until",type=int,choices=STEPS,default=80)
    s.add_argument("--k-low",type=int,default=28)
    s.add_argument("--k-high",type=int,default=36)
    s.add_argument("--grad",type=int,choices=(8,12),default=8)
    s.add_argument("--lr-scale",type=float,choices=(.25,1.0),default=1.0)
    a=s.parse_args();d=qual_device(a.device,a.expected_device);rt=source(a.source_root,a.source_manifest)
    {"smoke":smoke,"fit":fit,"grade":grade}[a.mode](rt,a,d)


if __name__=="__main__":
    main()
