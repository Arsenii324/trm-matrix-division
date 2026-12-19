#!/usr/bin/env python3
"""Public E10/E11 actor device qualification, not an experiment or provider launcher.

Requires a clean pinned public checkout. Reads only the public source and
selected public state-only weights. No published or private held data, downloads
or external services. Nothing learned by the fixture is retained or reused.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import replace
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

PIN = "563b42c5b1d4eef7cc82c81f3da2c56347b115b4"
EVIDENCE = Path("repro/2026-12-19/e11-steps/evidence")
ACTORS = ("strm", "attention", "pairs")
PANELS = ("strict", "random12", "random24")
B = 8
DTYPE = torch.float32
SOURCE = Path(__file__).read_bytes()
CPU = torch.device("cpu")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(s):
    return hashlib.sha256(s).hexdigest()


def fsha(p):
    return sha(p.read_bytes())


def arrsha(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        if isinstance(a, torch.Tensor):
            a = a.detach().contiguous().cpu().numpy()
        a = np.ascontiguousarray(a)
        h.update(str((a.shape,str(a.dtype))).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def git(root, *args):
    return subprocess.check_output(["git","-C",str(root),*args], stderr=subprocess.DEVNULL)


def read(p):
    return json.loads(p.read_bytes())


def exact_source(root, seed):
    p = root/EVIDENCE
    require(git(root,"rev-parse","HEAD").decode().strip()==PIN,
            "wrong exact released public commit")
    require(not git(root,"status","--porcelain","--untracked-files=no").strip(),
            "public tracked source or state bytes modified")
    selected = [str(EVIDENCE/x) for x in ("run.py","verify.py","receipt.json","sources.json")]
    selected += [str(EVIDENCE/f"models/{a}-{seed}.npz") for a in ACTORS]
    selected += ["experiments/E18/train.py", "experiments/S05/ebr/config/arch/ebr.yaml"]
    source_hashes = read(p/"sources.json")["recorded_source_sha256"]
    selected += [x for x in source_hashes if (root/x).is_file()
                 and Path(x).suffix in (".py", ".yaml", ".yml") and "/data/" not in x]
    selected = list(dict.fromkeys(selected))
    require(all((root/x).is_file() and not (root/x).is_symlink() for x in selected),
            "missing required public read-only source/model files")
    tree = {x:fsha(root/x) for x in selected}
    require(all(tree[x]==sha(git(root,"show",f"{PIN}:{x}")) for x in selected),
            "qualified bytes are not identical to the released git objects")
    sys.path.insert(0,str(p))
    try:
        import run as source
    finally:
        sys.path.pop(0)
    require(Path(source.__file__).resolve()==(p/"run.py").resolve(),"unexpected public replay import")
    require(Path(sys.modules["verify"].__file__).resolve()==(p/"verify.py").resolve(),"unexpected public receipt import")
    # Use exact public E18 graph shape/scale/credit definitions, never its
    # historical private machine/run bootstrap or artifact paths.
    e18 = dict(net=source.NET,torch=torch,F=torch.nn.functional, np=np,check=require,
               arms=SimpleNamespace(FixedInputs=source.ENERGY["FixedInputs"]))
    source.execute_defs(root/"experiments/E18/train.py",
                       ["SOURCE_ALPHA","SOURCE_LR","unpack","FixedScale","tensors","inner","alpha","setsteps"],
                       e18)
    return source, e18, tree


def make_path():
    r=random.Random(274124)
    n,m=16,6
    A=np.zeros((B,m,n),np.uint8)
    rhs=np.zeros((B,2,m),np.uint8)
    pins=np.zeros((B,n),np.int64)
    labels=np.zeros((B,2,n),np.int64)
    for i in range(B):
        sites=r.sample(range(n),13)
        v, observed=sites[:7],sites[7:]
        x=np.array([r.randrange(2) for _ in range(n)],dtype=np.int64)
        labels[i,0]=labels[i,1]=x
        labels[i,1,v[1:]]^=1
        pins[i]=x
        pins[i,v[1:]]=-1
        order=r.sample(range(m),m)
        for out,j in enumerate(order):
            row=[v[j],v[j+1],observed[j]]
            A[i,out,row]=1
            q=int(x[row].sum()%2)
            rhs[i,:,out]=[q,q^(j==0)]
    return A,rhs,pins,labels


def full_rank(rows,n):
    pivot=[0]*n
    for row in rows:
        rem=sum(1<<j for j in row)
        while rem:
            col=rem.bit_length()-1
            if not pivot[col]:
                pivot[col]=rem
                break
            rem^=pivot[col]
    return all(pivot)


def make_random(active):
    require(active in (12,24),"small registered toy sizes only")
    r=random.Random(952131+active)
    n,m=81,2*active
    all_rows=list(itertools.combinations(range(active),3))
    A=np.zeros((B,m,n),np.uint8)
    rhs=np.zeros((B,2,m),np.uint8)
    pins=np.zeros((B,n),np.int64)
    labels=np.zeros((B,2,n),np.int64)
    observed_factors=0
    for i in range(B):
        for _ in range(1000):
            rows=r.sample(all_rows,m)
            if full_rank(rows,active):
                break
        else:
            raise RuntimeError("no synthetic full-rank draw")
        sites=r.sample(range(n),active)
        x=np.array([r.randrange(2) for _ in range(n)],dtype=np.int64)
        # 6 fully unpinned active boards, 2 with exactly a third active pins.
        # Cover the formerly undefined all-ones/RHS1 factor deliberately.
        forced=list(rows[0]) if i in (3,7) else []
        extra=r.sample([k for k in range(active) if k not in forced],active//3-len(forced)) if forced else []
        for j in forced:
            x[sites[j]]=1
        pins[i]=x
        pins[i,sites]=-1
        labels[i,0]=labels[i,1]=x
        for j in forced+extra:
            pins[i,sites[j]]=x[sites[j]]
        for k,row in enumerate(rows):
            zz=[sites[j] for j in row]
            A[i,k,zz]=1
            rhs[i,:,k]=int(x[zz].sum()%2)
            observed_factors+=int(all(pins[i,j]>=0 for j in zz))
    require(observed_factors>=2,"all-observed factor control missing")
    return A,rhs,pins,labels


def panel(name):
    x=make_path() if name=="strict" else make_random(int(name[6:]))
    A,b,k,y=x
    I=((A[:,None]*y[:,:,None,:]).sum(-1)%2)==b
    require(I.all() and ((k[:,None]<0)|(y==k[:,None])).all()
            and (A.sum(-1)==3).all() and (k<0).any(1).all(),
            "invalid generated finite fixture")
    require(np.max(A.sum(1)) > 1 and np.any(A.sum(1)==0),"degree-zero/pair fixture missing")
    return x


def portable_start(shape, key):
    # Same exact int bytes on every CPU. Approximate Gaussian for transport
    # parity only; public archival Gaussian start is also checked separately.
    a=hashlib.shake_256(f"public-E11-device-v1:{key}".encode()).digest(math.prod(shape)*12)
    z=np.frombuffer(a,dtype=np.uint8).reshape(*shape,12).sum(-1,dtype=np.int32)
    return torch.from_numpy((z-1530).astype(np.float32)/256)


def state_hash(m):
    return arrsha(*m.state_dict().values())


def inner(m):
    return m.head.model.inner


def reset_rng(s,d):
    torch.random.set_rng_state(s["cpu"])
    if d.type=="cuda":
        torch.cuda.set_rng_state(s["cuda"],d)


def rng(d):
    return dict(cpu=torch.random.get_rng_state(),cuda=torch.cuda.get_rng_state(d) if d.type=="cuda" else None)


def same(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):
        return type(b)==type(a) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def cpu_state(a):
    if isinstance(a,torch.Tensor):return a.detach().cpu().clone()
    if isinstance(a,dict):return {k:cpu_state(v) for k,v in a.items()}
    if isinstance(a,tuple):return tuple(cpu_state(x) for x in a)
    if isinstance(a,list):return [cpu_state(x) for x in a]
    return a


def bind_shape(self,batch):
    n = batch.inputs.pins.shape[-1]
    require(batch.ix.device==batch.inputs.features.device==batch.inputs.pins.device,
            "Inputs, Batch indices and pin tensor on different devices")
    if self._bound is not batch.inputs or self.flat.device!=batch.ix.device:
        self._bound=batch.inputs
        self.flat=batch.inputs.features.flatten(0,1)
    return (batch.ix[:,None]*n+torch.arange(n,device=batch.ix.device)[None]).long()


def fixed_states(source,e18):
    Base=source.ENERGY["LatentTerms"]

    class FullPinsZero(Base):
        # Domain compatibility only: full clamps already have zero score and
        # derivatives. This supplies a valid index in that otherwise undefined
        # case without changing anything on the original supported domain.
        def forward(self,z,x,cos_sin):
            pins,A,rhs=source.NET.unpack(x)
            A=A.to(z)
            counts=(A@pins[...,1:]).round().long()
            key=counts[...,0]+3*counts[...,1]+9*rhs.round().long()
            key=torch.where(counts.sum(-1)==3,0,key)
            unary,pair=self.table(key).chunk(2,-1)
            state=self.proj(z)*pins[...,:1]
            grouped=A@state
            cross=.5*(grouped.square()-A@state.square())
            return (grouped*unary+cross*pair).sum((1,2))
    return e18["FixedScale"],FullPinsZero


@contextmanager
def install_transport(source,e18,wide):
    net=source.NET
    before=net.GRADED.copy(),net.TRAIN_STEPS.copy()
    with ExitStack() as st:
        st.enter_context(patch.object(net.RawRows,"bind",bind_shape))
        if wide:
            st.enter_context(patch.object(net,"unpack",e18["unpack"]))
        try:
            yield
        finally:
            net.GRADED.clear();net.GRADED.update(before[0])
            net.TRAIN_STEPS.clear();net.TRAIN_STEPS.update(before[1])


def select_batch(source,e18,x,view,d,wide):
    A,b,p,y=x
    r=dict(A=A,b=b[:,view],known=p)
    ref=(e18["tensors"](A,b[:,view],p,"train") if wide else source.NET.graph_tensors(r,"train"))
    if not wide:
        check=e18["tensors"](A,b[:,view],p,"train")
        require(torch.equal(ref.features,check.features) and torch.equal(ref.pins,check.pins),
                "public strict vs shape adapter packed inputs differ")
    dev=replace(ref,features=ref.features.to(d),pins=ref.pins.to(d))
    ix=torch.arange(B-1,-1,-1,device=d)
    out=dev.batch(ix)
    Y=torch.from_numpy(y[:,view].copy()).to(d)[ix]
    require(out.ix.device==Y.device==d and out.inputs.features.device==d and out.pins.device==d,
            "device mismatch before actor")
    return out,Y,ref


def model_and_opts(source,e18,cls,name,seed,d,N,wide,K,G):
    model=source.actor(name,seed).to(d)
    frozen=state_hash(model)
    if wide and name!="strm":
        op=inner(model).level.energy
        op.__class__=cls[0 if name=="attention" else 1]
    if wide:
        # Exact publicly released shape/credit configuration: evolve
        # K times, backpropagate through G, preserve last-three direct CE.
        e18["setsteps"](model,name,"credit",N,K,G)
        if name=="strm":
            source.NET.TRAIN_STEPS["strm"]=K
    if name!="strm":
        i=inner(model)
        cfg=i.config
        require(cfg.seq_len==N and cfg.cycles==K and cfg.grad_cycles==G
                and cfg.explore_k==2 and cfg.halt_max_steps==1 and not cfg.noisy_solution_init
                and not cfg.explore_reuse_prefix and not cfg.energy_compile and not cfg.descent_wrapper_compile,
                "unexpected native EBR device profile/shape")
    else:
        require(dict(model.named_buffers())["start"].device==d and model.start.shape==(32,)
                and source.NET.TRAIN_STEPS["strm"]==K and source.NET.GRADED["strm"]==G,
                "direct actor cast/rates/cycles")
    require(frozen==state_hash(model) and all(p.device==d and p.dtype==DTYPE for p in model.parameters()),
            "weight bytes or native parameter device/dtype drift")
    lr=source.RECEIPT["fits"][f"{name}-{seed}"]["peak_lr"]*(.25 if wide else 1)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01,foreach=False,fused=False)
    return model,opt


def synchronize(d):
    if d.type=="cuda":torch.cuda.synchronize(d)


def clock(fn,d):
    synchronize(d)
    a=b=None
    if d.type=="cuda":
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    t0,c0=time.perf_counter(),time.process_time()
    if a:a.record()
    z=fn()
    if b:b.record()
    synchronize(d)
    return z, dict(wall_s=time.perf_counter()-t0,cpu_s=time.process_time()-c0,
                   cuda_event_ms=None if a is None else a.elapsed_time(b))


@torch.no_grad()
def inference(source,m,name,batch,z,K,caps):
    m.eval(); trajectories=[]
    if name=="strm":
        l=m.block
        def keep(_,args,r):
            zz=r[0]
            before=trajectories[-1] if trajectories else m.start.expand_as(zz)
            trajectories.append(before+m.rates[None,None]*(zz-before))
        def decode(w):
            return m.read(source.NET.vendor.rms_norm(w[...,w.shape[-1]//2:],1e-5))
        run=lambda:m(batch,K)[0]
    else:
        i=inner(m);l=i.level
        ids=i.embed_tokens.bind(batch)
        n=batch.inputs.pins.shape[-1]
        expect=batch.ix[:,None]*n+torch.arange(n,device=batch.ix.device)[None]
        require(torch.equal(ids,expect) and i.embed_tokens.flat.device==ids.device,
                "raw incidence or index transport drift")
        z=z.to(device=ids.device,dtype=i.forward_dtype)
        require(z.shape==(B,n,32) and l.config.step_size==source.ARM[name],
                "latent shape / effective eval alpha mismatch")
        plan=source.SegmentPlan(cycles=K,noise_scale=z.new_tensor(0.))
        def keep(_,args,r):trajectories.append(r)
        run=lambda:i.rollout(z,{"inputs":ids},plan,noise=[torch.zeros_like(z)]*K)[1]
        decode=i.decode
    with l.register_forward_hook(keep):
        last=run()
    require(len(trajectories)==K,"not one continuing native state")
    whole=torch.stack([decode(trajectories[k-1]) for k in caps],1)
    require(torch.equal(last,whole[:,-1]) and bool(torch.isfinite(whole).all()),
            "source endpoint is inconsistent/nonfinite")
    return whole


def one_update(model,opt,name,batch,y,K,G):
    model.train()
    layer=model.block if name=="strm" else inner(model).level
    calls=[]
    def tracking(_,args):calls.append((len(args[0]),torch.is_grad_enabled()))
    opt.zero_grad(set_to_none=True)
    with layer.register_forward_pre_hook(tracking):
        loss=model.loss(batch,y)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    expected=[(B,False)]*(K-G)+[(B,True)]*G
    if name!="strm":expected=[(2*B,False)]*K+expected
    require(calls==expected,"actual native compute differs from the declared windows")
    require(bool(torch.isfinite(loss)) and bool(torch.isfinite(grad)) and float(grad)>0,
            "no valid parameter update")
    return (float(loss.detach()),float(grad),calls)


def snapshot(m,o,name,d):
    return cpu_state(dict(weights=m.state_dict(),optimizer=o.state_dict(),
                          explore=None if name=="strm" else inner(m).explore_state_dict(),rng=rng(d)))


def restore(m,o,name,state,d):
    m.load_state_dict(state["weights"],strict=True)
    o.load_state_dict(state["optimizer"])
    p=state["explore"]
    if name!="strm" and p is not None:
        inner(m).load_explore_state_dict({k:x.to(d) for k,x in p.items()})
    reset_rng(state["rng"],d)
    require(same(snapshot(m,o,name,d),state),"disk restore changed weight, momentum, exploration or RNG bytes")


def fit_probe(make,m,o,name,views,d,K,G,p):
    times=[];vals=[]
    for j in range(2):
        data,Y,_=views[j]
        z,stats=clock(lambda:one_update(m,o,name,data,Y,K,G),d)
        vals.append(z);times.append(stats)
    checkpoint=p/"qualification.pt"
    want=snapshot(m,o,name,d)
    require(name=="strm" or want["explore"] is not None,"native SXM challenger was not captured")
    with checkpoint.open("xb") as f:
        torch.save(want,f)
        f.flush();os.fsync(f.fileno())
    sz=checkpoint.stat().st_size
    data,Y,_=views[0]
    z,stats=clock(lambda:one_update(m,o,name,data,Y,K,G),d)
    vals.append(z);times.append(stats)
    standard=snapshot(m,o,name,d)
    new,newopt=make()
    restore(new,newopt,name,torch.load(checkpoint,map_location="cpu",weights_only=True),d)
    checkpoint.unlink()
    ré=one_update(new,newopt,name,data,Y,K,G)
    require(ré==z and same(snapshot(new,newopt,name,d),standard),
            "next real optimizer update not bit-identical after save/reload")
    return dict(update_count_on_main_copy=3,measured=times[1:],median_update_wall_s=statistics.median(v["wall_s"] for v in times[1:]),
                logical_calls=K if name=="strm" else 2*K,board_steps=B*K*(1 if name=="strm" else 3),
                differentiated_board_steps=B*G,native_train_K=K,native_train_G=G,unclipped_grad_norms=[v[1] for v in vals],
                checkpoint_bytes=sz,exact_same_backend_third_update=True,
                optimizer="AdamW eager, foreach=False, fused=False")


def mixed(source,m,name,x,d):
    if name=="strm":
        return None
    i=inner(m)
    z=portable_start((1,x.shape[1],32),"mixed-state").to(d).requires_grad_(True)
    y=x[:1]
    e=i.level.energy
    E=e(z,y,None)
    (force,)=torch.autograd.grad(E.sum(),z,create_graph=True)
    v=portable_start(tuple(z.shape),"mixed-direction").to(d)
    probe=torch.autograd.grad((force*v).sum(),(z,*e.parameters()),allow_unused=True)
    require(probe[0] is not None and float(probe[0].norm())>0
            and all(a is None or bool(torch.isfinite(a).all()) for a in probe),
            "native force derivative/HVP absent")
    g=sum(float(a.norm().square()) for a in probe[1:] if a is not None)**.5
    require(g>0 and bool((force[y[...,0]==0]==0).all()),"mixed parameter derivative or observed mask wrong")
    # Force check at the complete gradient scale, not a few output bits.
    return dict(force=force.detach().norm().item(),hvp=probe[0].norm().item(),mixed=g)


def verify_all_contexts(source,e18,cls,seed,d):
    if d.type!="cpu":
        # These checks are also run on the actual device. A smaller board
        # isolates the table/domain rather than measuring performance.
        pass
    m=source.actor("pairs",seed).to(d).double()
    original=inner(m).level.energy
    Fixed=cls[1]
    fixed=Fixed("raw").to(d).double()
    fixed.load_state_dict(original.state_dict())
    A=np.zeros((1,6,16),np.uint8); A[0,:,:3]=1
    z0=portable_start((1,16,32),"context-force").to(d).double()
    exact=neutral=bad=0
    for p,r in itertools.product(itertools.product((-1,0,1),repeat=3),(0,1)):
        k=np.zeros((1,16),np.int64);k[0,:3]=p
        b=np.full((1,6),r,np.uint8)
        x=e18["tensors"](A,b,k,"train").features.to(d).double()
        z=z0.clone().requires_grad_()
        e=fixed(z,x,None); gr=torch.autograd.grad(e.sum(),(z,*fixed.parameters()))
        if min(p)>=0:
            neutral+=1
            require(bool((e==0).all()) and all(bool((v==0).all()) for v in gr),"nonzero fully clamped score")
        if p.count(0)+3*p.count(1)+9*r==18:
            # Do NOT submit native OOB to CUDA: it would poison the runtime.
            require(p==(1,1,1) and r==1,"unsupported nonzero clamp context")
            bad+=1
            continue
        w=z0.clone().requires_grad_()
        e0=original(w,x,None); g0=torch.autograd.grad(e0.sum(),(w,*original.parameters()))
        require(torch.equal(e,e0) and all(torch.equal(a,b) for a,b in zip(gr,g0,strict=True)),
                "previously valid Pair score/force/parameter gradient changed")
        exact+=1
    require((exact,neutral,bad)==(53,16,1),"incomplete finite pin-domain check")
    return dict(unchanged_energy_and_gradients=exact,zero_fully_observed=neutral,
                offline_index18_out_of_bounds=bad)


def strict_original_identity(source,m,name,seed,x,caps):
    # The unmodified public clock, run only on new fixture CPU inputs.
    native, scope=source.original_loop()
    scope["CAP"]=tuple(caps)
    old=native["graph"](x[0],x[1][:,0],x[2])
    expected, receipt=scope["shape_track"](m,name,old,seed,source.ARM[name],B,caps[-1])
    idx=torch.arange(B)
    z=torch.randn((B,16,32),generator=torch.Generator().manual_seed(scope["fit"].step_rng(seed,0)))
    b=old.batch(idx)
    got=inference(source,m,name,b,z,caps[-1],caps)
    agree=(got[...,1]-got[...,0]).numpy()
    require(np.array_equal(agree,expected) and receipt["actual_module_calls"]==caps[-1],
            "ported logits differ from literal public E11 clock on same CPU fixture")
    return dict(raw_margin_count=int(agree.size),bitwise_cpu_original_clock=True)


def signature(d):
    o=dict(device=str(d),torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),
           os=platform.system(),machine=platform.machine(),fp32=True,torch_cuda=torch.version.cuda,
           threads=torch.get_num_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),tf32=False)
    if d.type=="cuda":
        p=torch.cuda.get_device_properties(d)
        o.update(name=p.name,capability=[p.major,p.minor],memory=p.total_memory,
                 cudnn=torch.backends.cudnn.version(),cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"])
    return o


def timings(x):
    return dict(samples=x,median_wall_ms=1e3*statistics.median(v["wall_s"] for v in x))


def run_cell(source,e18,classes,case,name,seed,d,tmp):
    wide=case!="strict"
    A,b,p,y=inputs=panel(case)
    n=A.shape[-1]
    k,g=(32,8) if wide else ((8,4) if name=="strm" else (6,3))
    caps=(1,8,16,32) if wide else (1,4,8,12)
    make=lambda:model_and_opts(source,e18,classes,name,seed,d,n,wide,k,g)
    with install_transport(source,e18,wide):
        torch.manual_seed(2213+seed)
        m,o=make()
        views=[select_batch(source,e18,inputs,r,d,wide) for r in (0,1)]
        z=portable_start((B,n,32),f"paired-view:{seed}:{case}")
        guard=None
        if d.type=="cpu" and not wide:
            guard=strict_original_identity(source,m,name,seed,inputs,caps)
        if d.type=="cuda":torch.cuda.reset_peak_memory_stats(d)
        clocks=[];po=[]
        for x,_,_ in views:
            l,_ = clock(lambda:inference(source,m,name,x,z,caps[-1],caps),d) # warm
            a,clk = clock(lambda:inference(source,m,name,x,z,caps[-1],caps),d)
            require(torch.equal(l,a),"frozen replay on same backend not exact")
            po.append(a.cpu().numpy());clocks.append(clk)
        pulse=mixed(source,m,name,views[0][0].inputs.features,d)
        training=fit_probe(make,m,o,name,views,d,k,g,tmp)
        return dict(nvars=n,neq=A.shape[1],batch=B,caps=list(caps),
                    public_parent_sha=source.RECEIPT["fits"][f"{name}-{seed}"]["state_sha256"],
                    input_bytes=arrsha(A,b,p,y),starts=None if name=="strm" else arrsha(z),
                    epsilon_note="direct logits checked; no task accuracy or production claims",
                    inference=timings(clocks),train=training,force_HVP=pulse,strict_cpu_clock=guard,
                    max_allocated_bytes=None if d.type=="cpu" else torch.cuda.max_memory_allocated(d),
                    max_reserved_bytes=None if d.type=="cpu" else torch.cuda.max_memory_reserved(d)), np.stack(po)


def compare(ref, proof, raw):
    old=read(ref)
    rp=ref.with_suffix(".npz")
    require(fsha(rp)==old["logits_npz_sha256"] and old["script_sha256"]==proof["script_sha256"]
            and old["public_commit"]==PIN and old["seed"]==proof["seed"] and old["source_files"]==proof["source_files"],
            "CPU reference was not from this exact bridge and release")
    require(old["stack"]["device"]=="cpu","expected literal owner CPU reference")
    out={}
    with np.load(rp,allow_pickle=False) as z:
        for cell, rec in proof["cells"].items():
            old_cell=old["cells"][cell]
            require(all(old_cell[k]==rec[k] for k in ("input_bytes","starts","public_parent_sha","caps")),
                    "input/start/weights changed between backends")
            a,b=z[cell],raw[cell]
            np.testing.assert_allclose(a,b,rtol=3e-4,atol=8e-5,err_msg=cell)
            x=a[...,1]-a[...,0]; y=b[...,1]-b[...,0]
            res=(x>0)!=(y>0)
            require(not (res & (np.abs(x)>2e-4)).any(),"different non-tie decisions")
            out[cell]=dict(logit_max_abs=float(np.max(np.abs(a-b))),sign_changes=int(res.sum()),
                           stable_sign_changes=0,comparisons=int(x.size))
    return out


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--public-repo",type=Path,required=True)
    a.add_argument("--device",choices=("cpu","cuda"),required=True)
    a.add_argument("--panel",choices=PANELS,action="append")
    a.add_argument("--seed",type=int,choices=(11,29,53),default=11)
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--reference",type=Path,help="exact owner CPU receipt for CUDA qualification")
    z=a.parse_args()
    require(z.output.suffix==".json" and not z.output.exists() and not z.output.with_suffix(".npz").exists(),
            "fresh .json/.npz output required")
    require((z.device=="cuda")==bool(z.reference),"for CUDA an exact CPU reference is required")
    d=CPU if z.device=="cpu" else torch.device("cuda:0")
    require(d.type=="cpu" or torch.cuda.is_available(),"no CUDA, no fallback")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    source,e18,files=exact_source(z.public_repo.resolve(),z.seed)
    cls=fixed_states(source,e18)
    panels=tuple(dict.fromkeys(z.panel or ("strict",)))
    raw={};proof=dict(public_commit=PIN,source_files=files,script_sha256=sha(SOURCE),stack=signature(d),seed=z.seed,
                      generated_unit_only=True,release_precision="fresh qualification, not original held replay",cells={})
    with tempfile.TemporaryDirectory(prefix=".e11-bridge-",dir=z.output.parent) as tmp0:
        tmp=Path(tmp0)
        if any(p!="strict" for p in panels):
            with install_transport(source,e18,True):
                proof["pair_domain_proof"]=verify_all_contexts(source,e18,cls,z.seed,d)
        for case, actor in itertools.product(panels,ACTORS):
            key=f"{case}-{actor}"
            proof["cells"][key],raw[key]=run_cell(source,e18,cls,case,actor,z.seed,d,tmp)
            print("native actor qualified",key,flush=True)
        if z.reference:
            proof["cross_backend"]=compare(z.reference,proof,raw)
        ch=tmp/"bridge.npz"
        np.savez_compressed(ch,**raw)
        proof["logits_npz_sha256"]=fsha(ch)
        c=tmp/"bridge.json"
        c.write_text(json.dumps(proof,sort_keys=True,allow_nan=False)+"\n")
        os.link(ch,z.output.with_suffix(".npz"))
        os.link(c,z.output)
    print("bridge-sealed",fsha(z.output),flush=True)


if __name__=="__main__":
    main()
