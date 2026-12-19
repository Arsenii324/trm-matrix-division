#!/usr/bin/env python3
"""Finite public Attention energy/Metal device probe, not model training.

A forced step always starts at literally the same recorded FP32 state.
A separate CPU-only perturbation trajectory tests possible amplification.
Uses only the pinned public graph actors, no old/private held data or service.
"""
from __future__ import annotations
import argparse, contextlib, dataclasses, hashlib, itertools, json, math, os, platform
from pathlib import Path
import random, statistics, subprocess, sys, tempfile, time
from types import SimpleNamespace
from unittest.mock import patch

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch

PIN="563b42c5b1d4eef7cc82c81f3da2c56347b115b4"
B=8; SEED=11
SHAPE=(81,24)
SNAPS=(0,1,7,15,31)
CAPS=(1,8,16,32)
SCALES=(2.0**-20,2.0**-16)
RTOL=3e-4; ATOL=8e-5; ROBUST=2e-4
CPU=torch.device("cpu")
SRC=Path(__file__).read_bytes()
REPLAY=Path("repro/2026-12-19/e11-steps/evidence")

def require(q,x):
    if not q: raise RuntimeError(x)

def sha(b):return hashlib.sha256(b).hexdigest()
def fsha(p):return sha(p.read_bytes())
def git(root,*cmd):return subprocess.check_output(["git","-C",str(root),*cmd])
def read(p):return json.loads(p.read_bytes())
def arrsha(*arrs):
    h=hashlib.sha256()
    for a in arrs:
        a=np.ascontiguousarray(asnp(a))
        h.update(str((a.shape,str(a.dtype))).encode());h.update(a.tobytes())
    return h.hexdigest()
def asnp(x):return x.detach().contiguous().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)
def stack(d):
    r=dict(device=str(d),os=platform.system(),machine=platform.machine(),
           macos=platform.mac_ver()[0],python=platform.python_version(),torch=str(torch.__version__),
           numpy=np.__version__,threads=torch.get_num_threads(),dtype="float32",
           determinism=torch.are_deterministic_algorithms_enabled(),fallback=False)
    if d.type=="cuda":
        r.update(name=torch.cuda.get_device_name(d),capability=list(torch.cuda.get_device_capability(d)),cuda=torch.version.cuda)
    elif d.type=="mps":
        r.update(built=torch.backends.mps.is_built(),available=torch.backends.mps.is_available(),
                 actual_allocated_bytes=torch.mps.current_allocated_memory())
    return r
def settings(d):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    if d=="mps":
        require(torch.backends.mps.is_built() and torch.backends.mps.is_available(),"MPS unavailable; no fallback")
        torch.mps.set_per_process_memory_fraction(.25)
    if d=="cuda":require(torch.cuda.is_available(),"CUDA unavailable; no fallback")
    z=torch.ones(1,device=d)
    require(z.device.type==d and (z*2).item()==2,"wrong actual selected device")
    return z.device

def public(root):
    require(git(root,"rev-parse","HEAD").decode().strip()==PIN,"exact public checkout required")
    require(not git(root,"status","--porcelain","--untracked-files=no").strip(),"tracked public source changed")
    e=root/REPLAY
    paths=[str(REPLAY/x) for x in ("run.py","verify.py","receipt.json")]
    paths += [str(REPLAY/f"models/{a}-{SEED}.npz") for a in ("strm","attention","pairs")]
    paths += ["ebrbench/tasks.py","ebrbench/models.py","ebrbench/vendor.py",
        "experiments/E09/graph/net.py","experiments/E10/arms.py","experiments/E10/pairs/context.py",
        "experiments/E18/train.py","experiments/S05/ebr/config/arch/ebr.yaml"]
    paths += git(root,"ls-tree","-r","--name-only",PIN,"experiments/S05/ebr/models").decode().splitlines()
    pin={}
    for q in paths:
        p=root/q
        require(p.is_file() and not p.is_symlink(),"missing required exact public file: "+q)
        s=fsha(p)
        require(s==sha(git(root,"show",f"{PIN}:{q}")),"public bytes differ: "+q)
        pin[q]=s
    sys.path.insert(0,str(e))
    try:import run as s
    finally:sys.path.pop(0)
    require(Path(s.__file__).resolve()==(e/"run.py").resolve(),"unexpected public source import")
    e18=dict(net=s.NET,torch=torch,F=torch.nn.functional,np=np,check=require,
             arms=SimpleNamespace(FixedInputs=s.ENERGY["FixedInputs"]))
    s.execute_defs(root/"experiments/E18/train.py",["unpack","tensors","FixedScale"],e18)
    return s,e18,pin

def full_rank(rows,n):
    pivot=[0]*n
    for row in rows:
        rem=sum(1<<j for j in row)
        while rem:
            col=rem.bit_length()-1
            if not pivot[col]:pivot[col]=rem;break
            rem^=pivot[col]
    return all(pivot)
def wide_fixture():
    # Exactly the existing v1 public-bridge random12 synthetic fixture.
    active=12;n,m=SHAPE;r=random.Random(952131+active)
    deck=list(itertools.combinations(range(active),3))
    A=np.zeros((B,m,n),np.uint8);rhs=np.zeros((B,2,m),np.uint8)
    pins=np.zeros((B,n),np.int64);labels=np.zeros((B,2,n),np.int64)
    for i in range(B):
        for _ in range(1000):
            rows=r.sample(deck,m)
            if full_rank(rows,active):break
        else:raise RuntimeError("no synthetic full-rank draw")
        sites=r.sample(range(n),active)
        x=np.array([r.randrange(2) for _ in range(n)],dtype=np.int64)
        forced=list(rows[0]) if i in (3,7) else []
        extra=r.sample([k for k in range(active) if k not in forced],active//3-len(forced)) if forced else []
        for j in forced:x[sites[j]]=1
        pins[i]=x; pins[i,sites]=-1
        labels[i,0]=labels[i,1]=x
        for j in forced+extra:pins[i,sites[j]]=x[sites[j]]
        for k,row in enumerate(rows):
            zz=[sites[j] for j in row]
            A[i,k,zz]=1;rhs[i,:,k]=int(x[zz].sum()%2)
    return A,rhs,pins,labels
def strict_fixture():
    r=random.Random(274124);n=16;m=6
    A=np.zeros((B,m,n),np.uint8);rhs=np.zeros((B,2,m),np.uint8)
    pins=np.zeros((B,n),np.int64);labels=np.zeros((B,2,n),np.int64)
    for i in range(B):
        sites=r.sample(range(n),13);v,observed=sites[:7],sites[7:]
        x=np.array([r.randrange(2) for _ in range(n)],dtype=np.int64)
        labels[i,0]=labels[i,1]=x;labels[i,1,v[1:]]^=1
        pins[i]=x;pins[i,v[1:]]=-1
        for out,j in enumerate(r.sample(range(m),m)):
            row=[v[j],v[j+1],observed[j]]
            A[i,out,row]=1;q=int(x[row].sum()%2);rhs[i,:,out]=[q,q^(j==0)]
    return A,rhs,pins,labels
def portable(shape,key):
    a=hashlib.shake_256(f"public-E11-device-v1:{key}".encode()).digest(math.prod(shape)*12)
    z=np.frombuffer(a,dtype=np.uint8).reshape(*shape,12).sum(-1,dtype=np.int32)
    return torch.from_numpy((z-1530).astype(np.float32)/256)
def binder(self,batch):
    n=batch.pins.shape[-1]
    require(batch.ix.device==batch.inputs.features.device,"indices/features on different devices")
    if self._bound is not batch.inputs or self.flat.device!=batch.ix.device:
        self._bound=batch.inputs;self.flat=batch.inputs.features.flatten(0,1)
    return (batch.ix[:,None]*n+torch.arange(n,device=batch.ix.device)[None]).long()
@contextlib.contextmanager
def adapters(s,e18,wide):
    with contextlib.ExitStack() as st:
        st.enter_context(patch.object(s.NET.RawRows,"bind",binder))
        if wide:st.enter_context(patch.object(s.NET,"unpack",e18["unpack"]))
        yield
def get_input(s,e18,inp,d,wide):
    A,b,p,y=inp
    require(np.array_equal((A[:,None]*y[:,:,None,:]).sum(-1)%2,b),"fixture labels/constraints changed")
    x=(e18["tensors"](A,b[:,0],p,"train") if wide else s.NET.graph_tensors(
        dict(A=A,b=b[:,0],known=p),"train"))
    x=dataclasses.replace(x,features=x.features.to(d),pins=x.pins.to(d))
    ix=torch.arange(B-1,-1,-1,device=d)
    return x.batch(ix),torch.from_numpy(y[:,0].copy()).to(d)[ix]
def model(s,e18,a,d,wide):
    m=s.actor(a,SEED).to(d).eval()
    require(all(x.device==d and x.dtype==torch.float32 for x in m.parameters()),"model device/dtype drift")
    if wide:
        require(a=="attention","this forced comparison is attention only")
        m.head.model.inner.level.energy.__class__=e18["FixedScale"]
    return m
def sync(d):
    if d.type=="cuda":torch.cuda.synchronize(d)
    if d.type=="mps":torch.mps.synchronize()
def run_clock(fn,d,n=4):
    sync(d);t=time.perf_counter();z=fn();sync(d)
    warm=time.perf_counter()-t
    times=[]
    for _ in range(n):
        sync(d);q=time.perf_counter();r=fn();sync(d)
        times.append(time.perf_counter()-q)
    exact=np.array_equal(asnp(z),asnp(r))
    require(exact,"same-backend frozen-repeat drift")
    return r,dict(warm_first_ms=1e3*warm,steady_ms=[1e3*q for q in times],
                  steady_median_ms=1e3*statistics.median(times),exact_repeat=True)
def ebr_io(m,batch):
    i=m.head.model.inner;ids=i.embed_tokens.bind(batch)
    with torch.no_grad():x=i.input_embeddings(ids);cs=i.cos_sin()
    require(x.device==ids.device and x.device==batch.pins.device,"actual EBR input residency")
    return i,x,cs
@torch.no_grad()
def step(i,z,x,cs):
    a=i.level(z,x,cs,noise=torch.zeros_like(z))
    require(a.device==z.device and a.dtype==torch.float32,"not native projected FP32 output")
    return a
@torch.no_grad()
def free_run(i,z,x,cs,count):
    path=[z]
    for _ in range(count):path.append(step(i,path[-1],x,cs))
    return path
def derivatives(i,z,x,cs):
    v=i.level.normalize_descent_state(z).detach().requires_grad_(True)
    var=portable(tuple(z.shape),"public-forced-mixed-direction").to(z.device)
    e=i.level.energy
    E=e(v,x,cs)
    (force,)=torch.autograd.grad(E.sum(),v,create_graph=True)
    u=torch.autograd.grad((force*var).sum(),(v,*e.parameters()),allow_unused=True)
    require(u[0] is not None and float(u[0].norm())>0 and all(q is None or bool(torch.isfinite(q).all()) for q in u),
            "native force/HVP invalid")
    alpha=sum(float(q.norm().square()) for q in u[1:] if q is not None)**.5
    require(alpha>0,"mixed parameter derivative absent")
    return dict(energy=asnp(E),force=asnp(force),hvp=asnp(u[0]),mix_norm=alpha,
                normalized=asnp(v),direction=asnp(var))
def norms(a):
    x=np.abs(a)
    return dict(max=float(x.max()),rms=float(np.mean(a.astype(np.float64)**2)**.5))
def parity(a,b):
    require(a.shape==b.shape and a.dtype==b.dtype==np.float32 and np.isfinite(a).all() and np.isfinite(b).all(),
            "comparison form/dtype")
    allow=np.isclose(a,b,rtol=RTOL,atol=ATOL)
    return dict(**norms(a-b),outside=int((~allow).sum()),n=int(a.size),passed=bool(allow.all()))
def decisions(a,b,p):
    x=a[...,1]-a[...,0];y=b[...,1]-b[...,0]
    change=(x>0)!=(y>0)
    return dict(raw=int(change.sum()),stable=int((change&(np.abs(x)>ROBUST)).sum()),
                free=int((change&(p<0)).sum()),stable_free=int((change&(p<0)&(np.abs(x)>ROBUST)).sum()))
def publish(out,manifest,raw=None):
    require(out.suffix==".json" and not out.exists() and not out.with_suffix(".npz").exists(),"fresh output required")
    with tempfile.TemporaryDirectory(prefix=".public-probe-",dir=out.parent) as p:
        p=Path(p)
        if raw is not None:
            v=p/"values.npz";np.savez_compressed(v,**raw)
            manifest["raw_sha256"]=fsha(v);os.link(v,out.with_suffix(".npz"))
        w=p/"proof.json";w.write_text(json.dumps(manifest,allow_nan=False,sort_keys=True)+"\n")
        os.link(w,out)
    print("sealed",out.name,fsha(out),flush=True)

def force_probe(args,d):
    s,e18,files=public(args.public_repo)
    inp=wide_fixture()
    with adapters(s,e18,True):
        m=model(s,e18,"attention",d,True)
        bat,_=get_input(s,e18,inp,d,True);i,x,cs=ebr_io(m,bat)
        require(i.level.config.step_size==64,"real frozen alpha was changed")
        start=portable((B,81,32),f"paired-view:{SEED}:random12").to(d)
        p0=asnp(bat.pins)
        proof=dict(schema="published-attention-forced-state-v1",script=fsha(Path(__file__)),
                   commit=PIN,source_files=files,stack=stack(d),seed=SEED,views=[0],
                   fixture_input_hash=arrsha(*inp),runtime_features_hash=arrsha(x),
                   weights_hash=s.RECEIPT["fits"]["attention-11"]["state_sha256"],affected_row=0,
                   original_order=list(range(B-1,-1,-1)),restriction="same states and frozen public operators only",
                   thresholds=dict(rtol=RTOL,atol=ATOL,robust_margin=ROBUST),forced_from_updates=list(SNAPS))
        arr={"runtime_features":asnp(x),"pins":p0}
        if d.type=="cpu":
            trace=free_run(i,start,x,cs,32)
            arr["states"]=np.stack([asnp(trace[k]) for k in SNAPS])
            arr["projected"]=np.stack([asnp(step(i,trace[k],x,cs)) for k in SNAPS])
            arr["logits"]=np.stack([asnp(i.decode(torch.from_numpy(z))) for z in arr["projected"]])
            require(all(np.array_equal(arr["projected"][j],asnp(trace[k+1])) for j,k in enumerate(SNAPS)),
                    "forced CPU step is not the literal free trajectory update")
            dx=derivatives(i,start,x,cs)
            for k in ("normalized","direction","energy","force","hvp"):arr[k]=dx[k]
            proof["mixed_parameter_gradient_norm"]=dx["mix_norm"]
            # Fixed one row/direction and absolute RMS doses chosen before output.
            change=portable((81,32),"perturb-cpu-row0").to(d)
            change=change/change.square().mean().sqrt()
            p={}
            for epoch in (0,7):
                base=trace[epoch]
                for eps in SCALES:
                    v=base.clone();v[0]+=eps*change
                    b=free_run(i,v,x,cs,32-epoch)
                    cap={}
                    for k in (q for q in CAPS if q>epoch):
                        a0,a1=trace[k][0],b[k-epoch][0]
                        y0,y1=asnp(i.decode(a0)),asnp(i.decode(a1))
                        cap[str(k)]=dict(latent_delta=norms(asnp(a0-a1)),logits=parity(y0,y1),
                                         flips=decisions(y0,y1,p0[0]))
                    p[f"from{epoch}:{eps}"]=dict(declared_rms=eps,actual_rms=norms(asnp(v[0]-base[0]))["rms"],caps=cap)
            proof["same_cpu_perturbations"]=p
            proof["claim"]="sensitivity only; not a claim about the cause of the prior CUDA divergence"
            ep=i.level.energy
            for key, v in ep.state_dict().items():arr["w:"+key]=asnp(v)
            arr["decoder"]=asnp(i.lm_head.weight)
        else:
            c=read(args.reference);r=args.reference.with_suffix(".npz")
            require(fsha(r)==c["raw_sha256"] and c["commit"]==PIN and c["stack"]["device"]=="cpu"
                    and c["script"]==proof["script"] and c["source_files"]==files
                    and c["fixture_input_hash"]==proof["fixture_input_hash"]
                    and c["runtime_features_hash"]==proof["runtime_features_hash"]
                    and c["weights_hash"]==proof["weights_hash"] and c["forced_from_updates"]==list(SNAPS),
                    "wrong exact common-state CPU reference")
            with np.load(r,allow_pickle=False) as z:
                states=z["states"].copy()
                require(np.array_equal(z["runtime_features"],asnp(x)) and np.array_equal(states[0],asnp(start)),
                        "forced state/same input/start not exact")
                actual=[];log=[]
                for Z in states:
                    v=step(i,torch.from_numpy(Z).to(d),x,cs)
                    actual.append(asnp(v))
                    log.append(asnp(i.decode(v)))
                arr["states"]=states
                arr["projected"]=np.stack(actual);arr["logits"]=np.stack(log)
                record={}
                for j,k in enumerate(SNAPS):
                    record[str(k)]=dict(next_update=k+1,source_state_sha=arrsha(states[j]),
                        projected=parity(z["projected"][j],arr["projected"][j]),
                        logits=parity(z["logits"][j],arr["logits"][j]),
                        flips=decisions(z["logits"][j],arr["logits"][j],p0))
                dx=derivatives(i,start,x,cs)
                dp={v:parity(z[v],dx[v]) for v in ("energy","force","hvp")}
                proof["derivative_operator"]=dict(**dp,mixed_parameter_norms=[c["mixed_parameter_gradient_norm"],dx["mix_norm"]])
                proof["forced_state_comparisons"]=record
                proof["cuda_or_mps_recurrence_not_inferred"]=True
        publish(args.output,proof,arr)

def strict_mps_check(args,d):
    require(d.type=="mps","this command must physically execute on MPS")
    s,e18,files=public(args.public_repo)
    rr={}
    inp=strict_fixture()
    with adapters(s,e18,False):
        for a in ("strm","attention","pairs"):
            d0={}
            C=model(s,e18,a,CPU,False);M=model(s,e18,a,d,False)
            bc,yc=get_input(s,e18,inp,CPU,False);bm,ym=get_input(s,e18,inp,d,False)
            z0=portable((B,16,32),f"paired-view:{SEED}:strict")
            def engine(q,b,dev):
                if a=="strm":return lambda:q(b,12)[0]
                i,x,cs=ebr_io(q,b);z=z0.to(dev)
                def fun():
                    for_next=free_run(i,z,x,cs,12)[-1]
                    return i.decode(for_next)
                return fun
            try:
                cpu,tc=run_clock(torch.no_grad()(engine(C,bc,CPU)),CPU)
                gpu,tg=run_clock(torch.no_grad()(engine(M,bm,d)),d)
                require(gpu.device==d,"inference CPU fallback")
                p=parity(asnp(cpu),asnp(gpu))
                bits=decisions(asnp(cpu),asnp(gpu),asnp(bc.pins))
                d0["actual_inference"]=dict(K=12,B=B,calibration="exact strict source weights on fresh finite fixture",
                          cpu=tc,mps=tg,logits=p,decisions=bits,
                          qualified=bool(p["passed"] and not bits["stable"]))
            except (RuntimeError,TypeError,NotImplementedError) as e:
                d0["actual_inference"]=dict(qualified=False,error=f"{type(e).__name__}: {e}")
            if a!="strm":
                try:
                    ic,xc,cc=ebr_io(C,bc);im,xm,cm=ebr_io(M,bm)
                    dc=derivatives(ic,z0,xc,cc);dm=derivatives(im,z0.to(d),xm,cm)
                    d0["actual_energy_HVP"]=dict(**{n:parity(dc[n],dm[n]) for n in ("energy","force","hvp")},
                                                   mixed_norm=[dc["mix_norm"],dm["mix_norm"]])
                except (RuntimeError,TypeError,NotImplementedError) as e:
                    d0["actual_energy_HVP"]=dict(error=f"{type(e).__name__}: {e}")
            # Never silently change the original FP64 Stablemax training path.
            M.train()
            try:
                v=M.loss(bm,ym)
                v.backward()
                n=torch.nn.utils.clip_grad_norm_(M.parameters(),1.,error_if_nonfinite=True,foreach=False)
                o=torch.optim.AdamW(M.parameters(),lr=1e-4,foreach=False,fused=False);o.step()
                d0["native_loss_training"]=dict(one_real_update=True,dtype=str(v.dtype),
                                                 actual_grad_norm=float(n))
            except (RuntimeError,TypeError,NotImplementedError) as e:
                d0["native_loss_training"]=dict(one_real_update=False,error=f"{type(e).__name__}: {e}")
            rr[a]=d0
    try:
        z=torch.ones(1,device=d,dtype=torch.float64)
        fp64=dict(device=str(z.device),accepted=True)
    except (RuntimeError,TypeError,NotImplementedError) as e:
        fp64=dict(accepted=False,error=f"{type(e).__name__}: {e}")
    publish(args.output,dict(schema="mac-mps-exact-e11-device-gate",stack=stack(d),sources=files,
         numerical_contract=dict(rtol=RTOL,atol=ATOL,robust_margin=ROBUST),float64=fp64,models=rr,
         label="separate inference/derivative support and original training admission; no training claims"))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("cmd",choices=("force","mps"))
    a.add_argument("--public-repo",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--device",choices=("cpu","cuda","mps"),required=True)
    a.add_argument("--reference",type=Path)
    p=a.parse_args()
    require(p.cmd!="force" or (p.device=="cpu")!=(p.reference is not None),
            "CPU makes reference; an actual GPU consumes its exact CPU reference")
    d=settings(p.device)
    (force_probe if p.cmd=="force" else strict_mps_check)(p,d)

if __name__=="__main__":
    main()
