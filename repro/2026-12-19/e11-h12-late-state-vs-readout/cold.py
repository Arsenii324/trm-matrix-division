"""Regrade saved frozen-state H12 observations without importing a model or Torch."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
D=Path(sys.argv[1])
H=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
original=json.loads((D/"RESULT.json").read_bytes())
npz=lambda p:{k:v for k,v in np.load(p,allow_pickle=False).items()}

def plant(role):
    p=npz(D/"input"/f"{role}-input.npz")
    z=npz(D/"input"/f"{role}-truth.npz")["truth"]
    a,b,known,orders=[p[k]for k in ("A","b","known","path")]
    for q in range(len(a)):
        # Cold reconstruct actual chain truth from signed rows: not using planted y or stored ordering.
        rows=[np.flatnonzero(r) for r in a[q]]
        free=set(np.flatnonzero(known[q]<0));y=np.broadcast_to(known[q],(2,25)).copy()
        unprocessed=list(range(12));path=[]
        while unprocessed:
            due=[r for r in unprocessed if len(free.intersection(rows[r]))==1]
            assert len(due)==1
            r=due[0];w=next(iter(free.intersection(rows[r])))
            assert (b[q,0,r]!=b[q,1,r])==(len(path)==0)
            z0=rows[r][rows[r]!=w]
            y[:,w]=b[q,:,r]^np.bitwise_xor.reduce(y[:,z0],axis=1)
            path.append(w);free.remove(w);unprocessed.remove(r)
        assert np.array_equal(path,orders[q]) and np.array_equal(y,z[q]) and not free
    return p,z

def normalize(x):
    return x/(np.sqrt(np.mean(x*x,axis=-1,keepdims=True,dtype=np.float32)+np.float32(1e-5),dtype=np.float32))

def grade(p,t,marg):
    # Physical row XOR, checking each three-literal result independently of paths/labels.
    s=(marg>0).astype(np.uint8)
    q,v,k,h=s.shape
    f=np.broadcast_to(p["known"][:,None,None,:],(q,v,k,25)).copy().astype(np.uint8)
    np.put_along_axis(f,np.broadcast_to(p["path"][:,None,None,:],s.shape),s,axis=-1)
    ids=np.where(p["A"])[2].reshape(q,12,3); assert (p["A"].sum(-1)==3).all()
    g=(np.arange(q)[:,None,None,None],np.arange(v)[None,:,None,None],np.arange(k)[None,None,:,None])
    x,y,z=(f[(*g,ids[:,None,None,:,j])] for j in range(3))
    ok=(x^y^z)==p["b"][:,:,None,:]
    both=ok.all(-1).all(1)
    assert np.array_equal(both,(f==t[:,:,None,:]).all((1,3)))
    truth=np.take_along_axis(t,p["path"][:,None,:],axis=-1)
    bit=(s==truth[:,:,None,:])
    return both,bit.all(1)

p,t=plant("measure"); c,truth=plant("cal"); plant("qual")
out={"per_seed":{},"scope":"frozen seeds11/29, fresh H12 only, structural/literal and ridge normal equations regrade; no native model execution"}
for s in (11,29):
    P=D/"raw"/f"s{s}-measurement.npz";Q=D/"raw"/f"s{s}-calibration-state.npz"
    m=npz(P);cc=npz(Q)
    o=original["results"][str(s)]
    assert H(P)==o["measurement_file_sha"]
    assert H(Q)==json.loads((D/"PROBE-LOCK.json").read_bytes())["files"][f"s{s}"]
    a=m["margin"]; caps=m["offsets"].tolist()
    assert a.shape==(64,2,2,11,12) and caps==[0,1,2,4,8,12,16,24,32,48,64]
    sam=np.stack((a[:,0,0],a[:,1,1]),axis=1)
    new=np.stack((a[:,1,0],a[:,0,1]),axis=1)
    stale=np.stack((a[:,0,1],a[:,1,0]),axis=1)
    both,pair=grade(p,t,sam);nb,pn=grade(p,t,new);ob,po=grade(p,t,stale)
    assert both.sum(0).tolist()==o["sham_whole"] and nb.sum(0).tolist()==o["switch_whole"]
    assert pair[:,:,-1].sum(0).tolist()==o["sham_far"] and pn[:,:,-1].sum(0).tolist()==o["switch_far"]
    assert np.array_equal(m["start_margin"][:,0],m["start_margin"][:,1])
    for j,k in enumerate(caps):
        assert np.array_equal(sam[:,0,j,k:],stale[:,0,j,k:]) and np.array_equal(sam[:,1,j,k:],stale[:,1,j,k:]),"physical locality violated"
    cof={};x0=cc["state128_unknown"];x1=m["state128_sham"]
    yfree=np.take_along_axis(truth,c["path"][:,None,:],axis=-1).astype(np.int16)*2-1
    sign=np.ones(64,dtype=np.int8);sign[np.random.default_rng(68124004+s).permutation(64)[:32]]=-1
    assert np.array_equal(cc["geometry_orient_sign"],sign)
    for k in ("slow","full","shuffle"):
        f0=normalize(x0 if k=="full"else x0[...,16:]).astype(np.float64);f1=normalize(x1 if k=="full"else x1[...,16:]).astype(np.float64)
        w=cc[k]
        design=f0.reshape(-1,len(w));target=(yfree if k!="shuffle"else yfree*sign[:,None,None]).ravel()
        normal=design.T@target
        e=np.linalg.norm((design.T@design+.1*len(design)*np.eye(len(w)))@w-normal,np.inf)/(1.+np.linalg.norm(normal,np.inf))
        assert e<2e-6
        score=f1@w;z=m[f"probe_scores_{k}"]
        assert np.max(np.abs(score-z))<2e-6 and np.array_equal(score>0,z>0)
        q,r=grade(p,t,score[:,:,None,:])
        assert int(q.sum())==o["late_readout_diagnostics"][k]["whole"] and int(r[:,:,11].sum())==o["late_readout_diagnostics"][k]["far"]
        prev=both[:,0];f=both[:,-1];newer=q[:,0]
        cof[k]=dict(whole=int(q.sum()),far=int(r[:,:,11].sum()),late_readout_gain_among_K64_successes_lost_at_K128=int((prev&~f&newer).sum()),
                    gain_only_among_initially_unsolved=int((~prev&~f&newer).sum()),normal_eq_residual=float(e),
                    independently_recomputed_margin_delta_max=float(np.max(np.abs(score-z))))
    weights=npz(D/"source/repro/2026-12-19/e11-steps/evidence/models"/f"strm-{s}.npz")
    logits=normalize(x1[...,16:])@weights["read.weight"].T
    forced=logits[...,1]-logits[...,0]
    assert np.max(np.abs(forced-sam[:,:,-1]))<1e-4 and np.array_equal(forced>0,sam[:,:,-1]>0)
    # Summaries retain root/d6/far counts; distinguish wrong-new from retention of the old answer.
    chosen=(0,12,24,48,64)
    dep=(0,5,11)
    pp=lambda a:{str(k):a[:,caps.index(k),dep].sum(0).tolist() for k in chosen}
    ix=both[:,0]
    out["per_seed"][str(s)]={"before_all_64":int(ix.sum()),"after_native":int(both[:,-1].sum()),
          "initial_native_success_lost":int((ix&~both[:,-1]).sum()),"initial_native_failure_gained":int((~ix&both[:,-1]).sum()),
          "switch_depths":[1,6,12],"switch_new_sign_correct_both":pp(pn),"switch_olds_correct_both":pp(po),
          "same_input_sham":pp(pair),
          "switch_final_new_whole_when_initial_valid":int((ix&nb[:,-1]).sum()),
          "switch_final_old_whole":int(ob[:,-1].sum()),
          "switch_final_new_whole":int(nb[:,-1].sum()),
          "different_native_k128_projection_max_abs":float(np.max(np.abs(forced-sam[:,:,-1]))),
          "probe":cof}
out["role_shapes"]={"qualification_pairs":32,"calibration_pairs":64,"measurement_pairs":64,"physical_block_calls":3584}
out["result_sha"]=H(D/"RESULT.json")
(D/"COLD.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
print("E11_LATE_STATE_COLD_PASS",H(D/"COLD.json"),json.dumps(out,sort_keys=True),flush=True)
