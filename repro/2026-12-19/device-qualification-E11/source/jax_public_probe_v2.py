#!/usr/bin/env python3
"""JAX functional port of the public, fixed FP32 Attention EBR operator only.

No optimizer, solving deployment, private tensors, or provider contact. Reads
the fresh synthetic forced-step reference with released weights. The exact
native FP64 Stablemax training path is NOT part of this device probe.
"""
import argparse, hashlib, json, os, platform
from pathlib import Path
import statistics,time

PIN="563b42c5b1d4eef7cc82c81f3da2c56347b115b4"
RTOL,ATOL=3e-4,8e-5

def require(test,reason):
    if not test:raise RuntimeError(reason)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def suite(args):
    # Explicit plugin: import/bootstrap first and never accept CPU fallback.
    os.environ["JAX_PLATFORMS"]=args.platform
    os.environ["JAX_ENABLE_X64"]="false"
    import jax
    import jax.numpy as j
    import numpy as np

    ds=jax.devices(args.platform)
    require(len(ds)>=1,"no selected platform")
    d=ds[0]
    require(d.platform.lower()==args.platform.lower(),"actual JAX device mismatch")
    if args.platform!="cpu":
        require(d.platform.lower() in ("metal","mps"),"no JAX Metal GPU fallback")
    jax.config.update("jax_default_matmul_precision","highest")

    def ready(t):
        return jax.tree_util.tree_map(lambda z:z.block_until_ready(),t)

    def bench(fn,args,n=4):
        t=time.perf_counter();a=ready(fn(*args))
        first=1e3*(time.perf_counter()-t)
        ms=[]
        for i in range(n):
            t=time.perf_counter();a=ready(fn(*args));ms.append(1e3*(time.perf_counter()-t))
        return a,dict(first_compile_transfer_already_done_ms=first,steady_samples_ms=ms,
                      steady_median_ms=statistics.median(ms))

    def transpose(a):
        return a.swapaxes(-1,-2)
    def rms(v):
        return v*jax.lax.rsqrt(j.mean(v*v,axis=-1,keepdims=True)+j.float32(1e-5))
    def linear(x,w):
        return x@transpose(w)
    def routing(W,prefix,dst,src,allowed):
        B,L,_=dst.shape;M=src.shape[1]
        q=linear(dst,W[prefix+"q.weight"]).reshape(B,L,2,16).transpose(0,2,1,3)
        k=linear(src,W[prefix+"k.weight"]).reshape(B,M,2,16).transpose(0,2,1,3)
        v=linear(src,W[prefix+"v.weight"]).reshape(B,M,2,16).transpose(0,2,1,3)
        allowed=allowed[:,None]
        tag=allowed.astype(j.float32)
        logits=q@transpose(k)/j.float32(4)+W[prefix+"tag"][None,:,None,None]*tag
        w=jax.nn.softmax(j.where(allowed,logits,j.float32(-1e30)),axis=-1)*tag
        data=(w*(1+W[prefix+"mix"][None,:,None,None]*tag))@v
        return linear(data.transpose(0,2,1,3).reshape(B,L,32),W[prefix+"o.weight"])
    def feed(W,prefix,x):
        return linear(jax.nn.silu(linear(x,W[prefix+"0.weight"])),W[prefix+"2.weight"])
    def energy(W,v,x):
        m=(x.shape[-1]-3)//2
        p=x[...,:3];a=x[...,3:3+m].swapaxes(1,2)>.5;b=x[:,0,3+m:]
        v=v*p[...,:1]+j.float32(4)*linear(p,W["pins.weight"])
        f=j.float32(4)*linear(j.stack((1-b,b),axis=-1),W["rhs.weight"])
        f=rms(f+routing(W,"block.v_to_f.",f,v,a))
        f=rms(f+feed(W,"block.fm.",f))
        v=rms(v+routing(W,"block.f_to_v.",v,f,a.swapaxes(1,2)))
        v=rms(v+feed(W,"block.vm.",v))
        n=linear(v,W["n_head.weight"])[...,0]
        m=linear(f,W["f_head.weight"])[...,0]
        return n.mean(-1) + m.mean(-1) if n.shape[-1]==16 and m.shape[-1]==6 else n.sum(-1)/16+m.sum(-1)/6
    def objective(W,v,x):
        return energy(W,v,x).sum()
    derivative=jax.grad(objective,argnums=1)
    def microstep(W,z,x):
        v=rms(z);force=derivative(W,v,x)
        w=v-j.float32(64)*force
        q=j.maximum(j.sqrt(j.mean(w*w,axis=(1,2),keepdims=True)),j.float32(1e-5))
        return w/q
    def differentiate(W,v,x,direction):
        E=energy(W,v,x)
        g,h=jax.jvp(lambda y:derivative(W,y,x),(v,),(direction,))
        wg=jax.grad(lambda ww:(derivative(ww,v,x)*direction).sum())(W)
        n=j.sqrt(sum((f*f).sum() for f in wg.values()))
        return E,g,h,n
    def loop(W,z,x,K):
        # Same microstep repeated on actual timestamps (one shared compiled
        # body); longer comparisons are not implied by one-step parity.
        def step_at(_,s):return microstep(W,s,x)
        return jax.lax.fori_loop(0,K,step_at,z)

    def delta(expected,actual):
        expected=np.asarray(expected);actual=np.asarray(actual)
        require(expected.shape==actual.shape and expected.dtype==actual.dtype==np.float32
                and np.isfinite(expected).all() and np.isfinite(actual).all(),"JAX precision/shape/finiteness")
        bad=~np.isclose(expected,actual,rtol=RTOL,atol=ATOL)
        diff=(expected-actual).astype(np.float64)
        return dict(n=int(diff.size),outside=int(bad.sum()),max=float(np.abs(diff).max()),
                    rms=float(np.square(diff).mean()**.5),qualified=not bool(bad.any()))

    receipt=args.reference
    old=json.loads(receipt.read_bytes())
    path=receipt.with_suffix(".npz")
    require(old["schema"]=="published-attention-forced-state-v1" and old["commit"]==PIN
            and old["stack"]["device"]=="cpu" and sha(path)==old["raw_sha256"],
            "expected fixed public forced-step CPU receipt and exact raw file")
    proof=dict(schema="jax-metal-public-fp32-ebr-operator-v1",reference_sha=sha(receipt),
               version=jax.__version__,jaxlib=jax.lib.__version__,platform=d.platform,
               device_kind=d.device_kind,device=str(d),os=platform.mac_ver()[0],
               stage="fresh frontend port; not PyTorch training, release replay, or end-to-end speed",
               precision="float32",native_ebr_fp64_loss_exercised=False,rtol=RTOL,atol=ATOL)
    with np.load(path,allow_pickle=False) as raw:
        x=jax.device_put(raw["runtime_features"],d)
        z=jax.device_put(raw["states"][0],d)
        v=jax.device_put(raw["normalized"],d)
        t=jax.device_put(raw["direction"],d)
        W={a[2:]:jax.device_put(raw[a],d) for a in raw.files if a.startswith("w:")}
        require(W and x.shape==(8,81,51) and z.shape==(8,81,32),"unregistered exact operator/fixture shape")
        micro=jax.jit(microstep)
        mixed=jax.jit(differentiate)
        u,clock=bench(micro,(W,z,x))
        E,g,h,pg=output=ready(mixed(W,v,x,t))
        for a in (u,*output):
            dev=a.device() if callable(a.device) else a.device
            require(dev==d,"JAX result is not resident on the selected backend")
        expected_mix=np.asarray(old["mixed_parameter_gradient_norm"],dtype=np.float32)
        proof["native_torch_CPU_control"]=dict(
            projected=delta(raw["projected"][0],u),
            scalar=delta(raw["energy"],E),
            force=delta(raw["force"],g),hvp=delta(raw["hvp"],h),
            parameter_mixed_grad_norm=delta(expected_mix,pg),timing_one_projected=clock)
        good=all(r["qualified"] for k,r in proof["native_torch_CPU_control"].items() if k!="timing_one_projected")
        if good:
            fo=jax.jit(loop,static_argnums=(3,))
            got,timing=bench(fo,(W,z,x,8))
            last=jax.device_put(raw["decoder"],d)
            logits=np.asarray(ready(linear(got,last)))
            # The CPU reference explicitly retained K7->8. This compares a
            # free-running eight updates with the same initial input, not a
            # false long-horizon parity claim.
            lc=delta(raw["logits"][2],logits)
            proof["compiled_fixed_K8"]=dict(timing=timing,logits=lc,
                changed_argmax=int((raw["logits"][2].argmax(-1)!=logits.argmax(-1)).sum()))
            forced={}
            carry=z
            for k in range(8):
                carry=micro(W,carry,x)
            carry=ready(carry)
            host_logits=np.asarray(ready(linear(carry,last)))
            proof["host_sequence_K8"]=dict(native_logits=delta(raw["logits"][2],host_logits),
                  compiled_vs_host_logits=delta(host_logits,logits),
                  native_argmax_changes=int((raw["logits"][2].argmax(-1)!=host_logits.argmax(-1)).sum()))
            for i,k in enumerate(old["forced_from_updates"]):
                v0=jax.device_put(raw["states"][i],d)
                v1=ready(micro(W,v0,x))
                l=np.asarray(ready(linear(v1,last)))
                forced[str(k)]=dict(next_update=k+1,projected=delta(raw["projected"][i],v1),
                    logits=delta(raw["logits"][i],l),
                    changes=int((raw["logits"][i].argmax(-1)!=l.argmax(-1)).sum()))
            proof["forced_additional"]=forced
            good=bool(good and lc["qualified"])
        proof["qualified_subset"]=bool(good)
    return proof

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--platform",choices=("cpu","METAL","mps"),required=True)
    a.add_argument("--reference",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    z=a.parse_args()
    require(not z.output.exists(),"fresh output required")
    try:
        p=suite(z)
    except Exception as e:
        p=dict(schema="jax-metal-public-fp32-ebr-operator-v1",qualified_subset=False,
               attempted_platform=z.platform,backend_not_verified=True,error=f"{type(e).__name__}: {e}")
    with z.output.open("x") as f:json.dump(p,f,sort_keys=True,allow_nan=False)
    print("sealed JAX operator evidence",sha(z.output),"qualified",p["qualified_subset"],flush=True)
    raise SystemExit(0 if p["qualified_subset"] else 2)

if __name__=="__main__":
    main()
