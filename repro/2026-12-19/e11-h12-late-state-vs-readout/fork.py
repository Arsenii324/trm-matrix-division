"""Bounded original E11 GraphSTRM state fork and independent frozen-latent readout."""
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from unittest.mock import patch

D=Path(os.environ["E11_FORK_D"])
W=Path("/workspace/scratch/9f4aa31a2d70")
EP=D/"source/repro/2026-12-19/e11-steps/evidence"
COMMON=W/"sapfir-colab-verification-20261218/strm-author-clean16/exposure-H16/admission.py"
LIMIT=json.loads((D/"ADMISSION.json").read_bytes())
def need(b,e):
    if not b: raise RuntimeError(e)
def H(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,x):
    with p.open("x",encoding="utf-8") as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write("\n")
def flag(w):
    if not isinstance(w,(str,bytes,Path)):return
    s=os.path.abspath(os.fsdecode(w))
    if s.startswith(str(W)+"/") or s.startswith("/tmp/"):raise PermissionError("E11 isolated fork has no W/shared tmp writes")
def audit(e,a):
    if e=="open":
        name,mode,fl=a
        if fl and fl&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):flag(name)
    if e in ("os.remove","os.mkdir","os.rmdir","os.chmod","os.chown","os.truncate","os.symlink","os.link","os.rename"):
        for p in (a[:2] if e in ("os.symlink","os.link","os.rename")else a[:1]):flag(p)
sys.addaudithook(audit)

import numpy as np
import torch

sys.path.insert(0,str(EP))
import run as op
need(Path(op.__file__).resolve()==EP/"run.py" and len(op.RECEIPT["fits"])==4,"not exact narrow referenced replay identity")
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

H0=12; N=25; BB=32
SEEDS=(11,29)
CAPS=(0,1,2,4,8,12,16,24,32,48,64)
SRC=D/"source/experiments/E11/wider_chain_replay.py"
code_hash=lambda b:hashlib.sha256(b).hexdigest()
def arr_sha(x):return code_hash(np.ascontiguousarray(x).tobytes())

def space(p):
    z=os.statvfs(p)
    return z.f_frsize*z.f_bavail
def avail_mem():
    return int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))*1024
def protect(tag,top=False):
    w,tmp,ram,mem=(space(W),space("/tmp"),space(D),avail_mem())
    need(H(COMMON)==LIMIT["guard_sha"]=="4b08c82af15166cd9083d986b981a4a448f6558a7eb7976389b5ba8e7138395a"
         and w>=LIMIT["W_floor"] and tmp>=LIMIT["tmp_floor"] and ram>=32*(1<<20) and mem>=(3 if top else 2)*(1<<30)
         and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=768*1024,"shared resource protection at "+tag)
    need(not (D/"PAUSE").exists(),"own experiment paused")
    put(D/"raw"/f"resource-{tag}.json",dict(w=w,tmp=tmp,ram=ram,mem=mem,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

def geometry_key(a):return tuple(sorted(tuple(np.where(row)[0]) for row in a))
def generate(role,seed,q):
    rng=np.random.default_rng(seed)
    template=np.array([[0,12,13]]+[[i-1,i,13+i] for i in range(1,H0)])
    A=np.zeros((q,H0,N),dtype=np.uint8)
    known=np.full((q,N),-1,dtype=np.int8); vertices=np.zeros((q,H0),dtype=np.int16)
    root=np.zeros(q,dtype=np.int16); truth=np.zeros((q,2,N),dtype=np.uint8)
    b=np.zeros((q,2,H0),dtype=np.uint8)
    for i in range(q):
        p=rng.permutation(N);r=rng.permutation(H0)
        A[i,np.arange(H0)[:,None],p[template[r]]]=1
        root[i]=np.where(r==0)[0][0];vertices[i]=p[:H0]
        truth[i,0]=rng.integers(0,2,size=N,dtype=np.uint8)
        truth[i,1]=truth[i,0];truth[i,1,vertices[i]]^=1
        known[i,p[H0:]]=truth[i,0,p[H0:]]
        b[i]=((truth[i]@A[i].T)&1)
    need(((b[:,0]^b[:,1]).sum(1)==1).all() and (b[np.arange(q),0,root]!=b[np.arange(q),1,root]).all()
         and (A.sum(1)[known>=0]==1).all() and (A.sum(2)==3).all(),"input single root edit / no reused pins")
    out=dict(A=A,b=b,known=known,path=vertices,root=root)
    np.savez_compressed(D/"input"/f"{role}-input.npz",**out)
    np.savez_compressed(D/"input"/f"{role}-truth.npz",truth=truth)
    return out,truth

def frozen_data():
    oldfile=D/"input/previous-published-H12-input-only.npz"
    with np.load(oldfile,allow_pickle=False) as ff: used={geometry_key(a) for a in ff["A"]}
    need(len(used)==64,"original H12 input-only custody changed")
    x={}
    for role,seed,n in (("qual",68124001,32),("cal",68124002,64),("measure",68124003,64)):
        p,y=generate(role,seed,n); geom={geometry_key(a) for a in p["A"]}
        need(len(geom)==n and not geom&used,"fresh geometry overlap")
        used|=geom;x[role]=(p,y)
    doc={str(p.name):{"sha256":H(p),"bytes":p.stat().st_size}for p in sorted((D/"input").glob("*.npz"))}
    put(D/"INPUT-LOCK.json",dict(files=doc,structure="H12/n25 B32; 13 pins used once; all distinct geometry incidence",
                               roles=dict(qual=32,cal=64,measure=64),old_generated_role="input-only exclusion; no old sign/outcome archive present"))
    return x

ns=dict(net=op.NET,torch=torch,np=np,F=torch.nn.functional)
op.execute_defs(SRC,["graph","unpack"],ns)
wide,unpack=ns["graph"],ns["unpack"]
def typed(p,v,ix):
    return wide(p["A"][ix],p["b"][ix,v],p["known"][ix]).batch(torch.arange(len(p["A"][ix])))
def prepare(m,bb):
    pins,A,rhs=unpack(bb.inputs.features[bb.ix])
    return m.pins(pins),m.rhs(torch.stack((1-rhs,rhs),-1)),A
def state0(m,x):return m.start.expand_as(x[0])
def features(m,z,full=False):
    return op.NET.vendor.rms_norm(z if full else z[...,m.width//2:],1e-5)
def read(m,z):
    return m.read(features(m,z))
def delta(m,z,x):
    p,f,A=x
    zz,_=m.block(op.NET.vendor.rms_norm(z,1e-5)+p,f,A,m.hard)
    return z+m.rates[None,None]*(zz-z)
def path_mat(t,ids):
    return t[torch.arange(ids.shape[0])[:,None],torch.from_numpy(ids.astype(np.int64))]
def floatmargin(m,z,ids):
    r=path_mat(read(m,z),ids)
    return (r[...,1]-r[...,0]).cpu().numpy()

def qualifier(m,u):
    report=[]
    for v in (0,1):
        b=typed(u,v,slice(None));spec=prepare(m,b);state=state0(m,spec);otr=[];manual=[]
        def seen(mod,args,z0):
            nonlocal state
            state=state+m.rates[None,None]*(z0[0]-state)
            otr.append(state.clone())
        with m.block.register_forward_hook(seen):
            native,nh=m(b,128)
        z=state0(m,spec)
        for k in range(128):
            z=delta(m,z,spec);manual.append(z.clone())
        eq=[torch.equal(a,b0) for a,b0 in zip(otr,manual,strict=True)]
        need(len(otr)==128 and all(eq) and torch.equal(read(m,z),native)
             and torch.equal(m.halt(features(m,z).mean(1)).flatten(),nh),"source native carried-EMA replay not exact")
        report.append(dict(view=v,states_bitwise_exact=sum(eq),native_output_sha=arr_sha(native.numpy()),
                           source_exact_within_backend=True,steps=128,first_and_last_native_state_sha=[arr_sha(z.numpy()) for z in (otr[0],otr[-1])]))
    return report

def fitted_features(m,p):
    Q=len(p["A"])
    result=np.empty((Q,2,H0,32),dtype=np.float32)
    for st in range(0,Q,BB):
        sl=slice(st,st+BB)
        for v in (0,1):
            z0=prepare(m,typed(p,v,sl));z=state0(m,z0)
            for k in range(128):z=delta(m,z,z0)
            result[sl,v]=path_mat(z,p["path"][sl]).cpu().numpy()
    return result

def knownfree(p,y):
    # Literal planted labels are accessed only by independent calibration/scoring.
    return np.take_along_axis(y,np.broadcast_to(p["path"][:,None,:],(len(y),2,H0)),axis=2)
def control_fit(m,s,p,y):
    lat=fitted_features(m,p)
    gold=knownfree(p,y).astype(np.int16)*2-1
    change=np.ones(len(gold),dtype=np.int8)
    change[np.random.default_rng(68124004+s).permutation(len(gold))[:32]]=-1
    csg=gold*change[:,None,None]
    u=torch.from_numpy(lat)
    fs=features(m,u).numpy().astype(np.float64);ff=features(m,u,full=True).numpy().astype(np.float64)
    def reg(x,t):
        x=x.reshape(-1,x.shape[-1]);t=t.reshape(-1)
        w=np.linalg.solve(x.T@x+0.1*len(x)*np.eye(x.shape[-1]),x.T@t)
        need(np.isfinite(w).all() and np.linalg.norm(w)>0,"meaningless or invalid probe")
        return w
    w={"slow":reg(fs,gold),"full":reg(ff,gold),"shuffle":reg(fs,csg)}
    np.savez_compressed(D/"raw"/f"s{s}-calibration-state.npz",state128_unknown=lat,geometry_orient_sign=change,
                        rng=np.array(68124004+s),**w)
    return w

def measurement(m,p):
    Q=len(p["A"])
    raw=np.empty((Q,2,2,len(CAPS),H0),dtype=np.float32) # case, carried origin, suffix RHS, physical cap, depth
    z64=np.empty((Q,2,H0,32),dtype=np.float32)
    z128=np.empty((Q,2,H0,32),dtype=np.float32)
    raw0=np.empty((Q,2,H0),dtype=np.float32)
    max_pre=0.
    for q in range(0,Q,BB):
        sl=slice(q,q+BB); ids=p["path"][sl]
        x=[prepare(m,typed(p,v,sl)) for v in (0,1)]
        for i,k in enumerate((0,2)):
            need(torch.equal(x[0][k],x[1][k]),"switch altered pins or incidence")
        for t in range(BB):
            r=p["root"][q+t];f=x[0][1][t].clone();g=x[1][1][t].clone()
            f[r]=0;g[r]=0
            need(torch.equal(f,g),"non-root RHS feature changed")
        for origin in (0,1):
            z=state0(m,x[origin]);raw0[sl,origin]=floatmargin(m,z,ids)
            for _ in range(64):z=delta(m,z,x[origin])
            z64[sl,origin]=path_mat(z,ids).numpy()
            initial=z.clone()
            for suffix in (0,1):
                k0=initial.clone()
                for off in range(65):
                    if off in CAPS:
                        raw[sl,origin,suffix,CAPS.index(off)]=floatmargin(m,k0,ids)
                    if off<64:k0=delta(m,k0,x[suffix])
                if origin==suffix:z128[sl,origin]=path_mat(k0,ids).numpy()
        need(np.array_equal(raw0[sl,0],raw0[sl,1]),"K0 has unexpected input-effect")
    for j,k in enumerate(CAPS):
        if k<H0:
            e=raw[:,[0,1],[1,0],j,k:]-raw[:,[0,1],[0,1],j,k:]
            max_pre=max(max_pre,float(np.max(np.abs(e))))
    need(max_pre==0.0,"nonlocal switch effect before physical distance, qualification failure")
    need(np.array_equal(raw[:,[0,1],[0,1],0],raw[:,[0,1],[1,0],0]),"same state K64 not identical")
    return raw,z64,z128,raw0,max_pre

def literal(p,y,z):
    # [case, RHS version in canonical order, clock, unknown along dependency path]
    Q=len(y);want=np.take_along_axis(y,p["path"][:,None,:],axis=2)
    right=(z==want[:,:,None,:])
    word=np.broadcast_to(p["known"][:,None,None,:],(Q,2,z.shape[2],N)).copy()
    idx=np.broadcast_to(p["path"][:,None,None,:],z.shape)
    np.put_along_axis(word,idx,z,axis=-1)
    eq=(np.einsum("qhn,qvkn->qvkh",p["A"],word,dtype=np.int16,optimize=False)&1)==p["b"][:,:,None,:]
    need(np.array_equal(eq.all(-1),right.all(-1)),"literal row check does not match reconstructed planted binary witness")
    return right
def metric(p,y,score):
    z=score>0
    rt=literal(p,y,z)
    by=rt.all(1)
    return dict(raw_exact=by.all(-1),by=by,far=by[...,-1],bits=rt)
def summarize(p,y,a,z128,w):
    # Orient switch branches by *suffix* RHS; no state treated as a new independent geometry.
    sh=a[:,[0,1],[0,1]]; sw=a[:,[1,0],[0,1]]
    ns=metric(p,y,sh); nt=metric(p,y,sw)
    status=ns["raw_exact"][:,0];ix=status
    gt=knownfree(p,y).astype(np.int16)*2-1
    src=np.take_along_axis(y[:,::-1],p["path"][:,None,:],axis=2).astype(np.int16)*2-1
    deltaa=(a[:,[0,1],[1,0]]-sh) * src[:,:,None,:]
    n=len(p["A"])
    report={"geometries":n,"initial_both_native_whole":int(ix.sum()),"clock_offsets":list(CAPS),
            "sham_whole":ns["raw_exact"].sum(0).tolist(),"switch_whole":nt["raw_exact"].sum(0).tolist(),
            "sham_far":ns["far"].sum(0).tolist(),"switch_far":nt["far"].sum(0).tolist(),
            "switch_aligned_median_per_depth":np.median(deltaa,axis=(0,1)).tolist(),
            "switch_positive_both_directions_per_depth":(deltaa>0).all(1).sum(0).tolist(),
            "suffix_state_history_diff_sign_any_site":int(np.any((sh[:,:,-1]>0)!=(sw[:,:,-1]>0),axis=(1,2)).sum()),
            "suffix_state_history_diff_sign_both_pairs_per_depth":((sh[:,:,-1]>0)!=(sw[:,:,-1]>0)).all(1).sum(0).tolist(),
            "conditioned_original_whole_at_K64":dict(n=int(ix.sum()),sham=ns["raw_exact"][ix].sum(0).tolist(),
                switched=nt["raw_exact"][ix].sum(0).tolist(),sham_far=ns["far"][ix].sum(0).tolist(),switched_far=nt["far"][ix].sum(0).tolist())}
    # These are diagnostic scores only, on unmodified trajectories and only calibration-fitted tiny readouts.
    z=torch.from_numpy(z128)
    fslow=op.NET.vendor.rms_norm(z[...,16:],1e-5).numpy().astype(np.float64)
    ffull=op.NET.vendor.rms_norm(z,1e-5).numpy().astype(np.float64)
    scores={"native_128":sh[:,:,-1]}
    for k in ("slow","full","shuffle"):scores[k]=(ffull if k=="full"else fslow)@w[k]
    orig=ns["raw_exact"][:,-1]; ro={}
    for k,sc in scores.items():
        rr=metric(p,y,sc[:,:,None,:]); ok=rr["raw_exact"][:,0]
        ro[k]=dict(whole=int(ok.sum()),far=int(rr["far"].sum()),distances=rr["by"][:,0].sum(0).tolist(),
                   correct_free_bits=int(rr["bits"].sum()),free_denominator=2*n*H0,
                   newly_correct_whole=int((ok&~orig).sum()),lost_native_whole=int((orig&~ok).sum()),
                   correct_aligned_margin_median=float(np.median(sc*gt)))
    report["late_readout_diagnostics"]=ro
    return report,scores

def main():
    protect("pre",True); data=frozen_data()
    models={}; check={}; param={};logcalls={}
    for s in SEEDS:
        m=op.actor("strm",s).eval()
        need(not m.training and m.width==32 and torch.get_num_threads()==1 and torch.get_num_interop_threads()==1
             and m.start.device.type=="cpu" and m.start.dtype==torch.float32 and not dict(m.named_parameters()).get("start"),
             "unexpected actor/runtime; not publication graph")
        before=op.state_sha({k:v.detach().numpy() for k,v in m.state_dict().items()})
        need(before==op.RECEIPT["fits"][f"strm-{s}"]["state_sha256"],"wrong pinned E11 weights")
        models[s]=(m,before)
    with torch.no_grad(),patch.object(op.NET,"unpack",unpack):
        for s,(m,_) in models.items():
            ticks=[0]
            def counted(*_):ticks[0]+=1
            q0,_=data["qual"];cal,cy=data["cal"]
            with m.block.register_forward_pre_hook(counted):
                check[s]=qualifier(m,q0);n=ticks[0];need(n==512,"qualification physical calls")
                param[s]=control_fit(m,s,cal,cy);need(ticks[0]-n==512,"calibration physical calls")
            logcalls[s]=dict(qualification=n,calibration=ticks[0]-n)
        put(D/"PROBE-LOCK.json",dict(files={f"s{s}":H(D/"raw"/f"s{s}-calibration-state.npz") for s in SEEDS},
            instruction="calibration has ended; no measurement geometry evaluated before this lock"))
        allr={}
        for s,(m,before) in models.items():
            protect(f"before_measure_{s}")
            p,y=data["measure"];ticks=[0]
            def counted(*_):ticks[0]+=1
            with m.block.register_forward_pre_hook(counted):
                a,z64,z128,k0,pre=measurement(m,p)
            need(ticks[0]==768,"fork physical calls")
            logcalls[s]["measurement"]=ticks[0]
            report,scores=summarize(p,y,a,z128,param[s])
            np.savez_compressed(D/"raw"/f"s{s}-measurement.npz",margin=a,state64_sham=z64,state128_sham=z128,start_margin=k0,
                       offsets=CAPS,**{f"probe_scores_{k}":v for k,v in scores.items() if k!="native_128"})
            report.update(no_effect_before_distance_max_abs=pre,weight_state_sha=before,
                          measurement_file_sha=H(D/"raw"/f"s{s}-measurement.npz"))
            after=op.state_sha({k:v.detach().numpy() for k,v in m.state_dict().items()})
            need(before==after,"checkpoint state mutated")
            allr[s]=report
        protect("post")
    put(D/"RESULT.json",dict(cohorts=dict(qual=32,cal=64,measure=64),h=12,n=25,batch=32,
                             checked_native=check,physical_block_calls=logcalls,results=allr,
                             runtime=dict(torch=str(torch.__version__),numpy=str(np.__version__),dtype="float32",threads=1),
                             prep_files_sha={x:H(D/x) for x in ("PRELOCK.md","ADMISSION.json","INPUT-LOCK.json","PROBE-LOCK.json","fork.py")},
                             no_weight_updates=True,no_original_test_outcomes_opened=True,development_only_diagnostic=True))
    for s,r in allr.items():
        print("E11_FORK_ACTUAL",s,"initial_both",r["initial_both_native_whole"],
              "sham_whole",r["sham_whole"],"switch_whole",r["switch_whole"],"probe",r["late_readout_diagnostics"],flush=True)
    print("E11_FORK_ACTUAL_SEALED",H(D/"RESULT.json"),logcalls,flush=True)

if __name__=="__main__":main()
