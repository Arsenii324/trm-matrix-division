"""One fixed E10/L19 trajectory at physical K, explicit source operator and shape custody."""
from pathlib import Path
import math,time
import numpy as np
import torch
import l19_data as d
import train as t
import l19_fit as f
from bench_bank import check,digest
def opening(seed,h,j,like,W):
    return torch.randn((like,W,32),generator=torch.Generator().manual_seed(
        int(np.random.SeedSequence([371208,seed,h,j]).generate_state(1,dtype=np.uint64)[0])))
def infer(m,a,d0,s,h,caps,*,batch=8,compact=False,direct=False,mult=None):
    """Numerical returns only: ignores all labels/case-root metadata."""
    A,b,P=(d0[k]for k in ('A','b','known'))
    Q,H,W=A.shape;last=int(max(caps));caps=tuple(caps)
    check(H==h and b.shape==(Q,2,h) and P.shape==(Q,W) and
          tuple(sorted(set(caps)))==caps and (not direct or len(caps)==1),'bad physical evaluation request')
    m.eval();step=0.
    if a!='strm':
        ii=t.inner(m)
        step=t.alpha(a,'reach',f.INFER_MUL[a] if mult is None else mult)
        ii.config.step_size=step
        check(ii.level.config.step_size==step,'true source config did not install alpha')
    J=math.ceil(Q/batch); hits=set(caps)
    starts={}; actstarts={}; raw=[];ties=0;counts=0; total_cpu=0.;total_wall=0.
    rp=np.nonzero(A.sum(1))[1].reshape(Q,-1)if compact else None
    if compact:
        check(rp.shape==(Q,2*H+1) and (P[A.sum(1)==0]>=0).all(),'compact must remove only unused known variables')
    @torch.no_grad()
    def one(j,aA,bv,pp,mt):
        x=t.tensors(aA,bv,pp,'eval')
        lot=x.batch(torch.arange(len(aA)))
        cursor=0;save={};state=None
        if a=='strm':
            layer=m.block
            go=lambda:m(lot,last)[0]
            decode=lambda z:m.read(t.net.vendor.rms_norm(z[...,m.width//2:],1e-5))
            def keep(mod,args,result):
                nonlocal state,cursor
                zz=result[0]
                z=state if state is not None else m.start.expand_as(zz)
                state=z+m.rates[None,None]*(zz-z)
                cursor+=1
                if cursor in hits:save[cursor]=state
        else:
            layer=ii.level
            tok=ii.embed_tokens.bind(lot)
            allz=opening(s,h,j,len(lot.ix),W)
            z0=allz if mt is None else allz[torch.arange(len(lot.ix))[:,None],torch.from_numpy(mt)]
            pure=digest(allz.numpy().tobytes());used=digest(z0.numpy().tobytes())
            if j in starts:
                check(starts[j]==pure and actstarts[j]==used,'literal paired views have different starts')
            else: starts[j]=pure;actstarts[j]=used
            plan=t.net.vendor.SegmentPlan(cycles=last,noise_scale=z0.new_tensor(0.))
            go=lambda:ii.rollout(z0,{"inputs":tok},plan,noise=[torch.zeros_like(z0)]*last)[1]
            decode=ii.decode
            def keep(mod,args,z):
                nonlocal cursor
                cursor+=1
                if cursor in hits:save[cursor]=z
        if direct:
            logits=go()[:,None]
        else:
            with layer.register_forward_hook(keep):
                final=go()
            check(cursor==last and tuple(save)==caps,'trace was not one physical K-step path')
            logits=torch.stack([decode(save[k])for k in caps],1)
            check(torch.equal(final,logits[:,-1]),'captured and direct endpoint logits differ')
        check(bool(torch.isfinite(logits).all()),'nonfinite model output')
        pred=logits.argmax(-1).numpy()
        tie=((logits[...,0]==logits[...,1])&(torch.from_numpy(pp)[:,None,:]<0)).sum().item()
        return np.where(pp[:,None,:]>=0,pp[:,None,:],pred).astype(np.uint8),int(tie)
    for v in range(2):
        accum=[]
        for j in range(J):
            sl=slice(j*batch,(j+1)*batch); rows=A[sl];pp=P[sl];mt=None if rp is None else rp[sl]
            if mt is not None:
                rows=np.take_along_axis(rows,mt[:,None,:],axis=-1)
                pp=np.take_along_axis(pp,mt,axis=-1)
            start,wall=time.process_time(),time.perf_counter()
            bi,more=one(j,rows,b[sl,v],pp,mt)
            if mt is not None:
                z=np.broadcast_to(P[sl,None,:],(len(rows),len(caps),W)).copy()
                np.put_along_axis(z,mt[:,None,:],bi,axis=-1)
                check((z>=0).all(),'not a complete absolute middle-board emission')
                bi=z.astype(np.uint8)
            total_cpu+=time.process_time()-start
            total_wall+=time.perf_counter()-wall
            ties+=more;counts+=last;accum.append(bi)
        raw.append(np.concatenate(accum,axis=0))
    raw=np.stack(raw,axis=1)
    check(raw.shape==(Q,2,len(caps),W) and counts==2*J*last,'physical count/path dims')
    return raw,dict(start_sha=starts,active_start_sha=actstarts,physical_module_calls=counts,batch=batch,microsteps=last,
                    n_chains=1,actual_alpha=step,mean_cpu_ms=total_cpu*1000/(Q*2),cpu_s=total_cpu,wall_s=total_wall,
                    compact=compact,physical_site_width=W if not compact else 2*h+1,recorded_output_ties=ties,
                    timing_kind='direct physical one-cap emission' if direct else 'one continued max-cap trace, instrumentation included')

def score(x,bits):
    """Exact grade; bits are legal only if every constraint and the observed values match."""
    A,b,p,y,o=(x[k]for k in ('A','b','known','truth','order'))
    check(bits.dtype==np.uint8 and np.isin(bits,[0,1]).all() and ((p[:,None,None]<0)|(bits==p[:,None,None])).all(),'typed returned bits/pins')
    # Verified by the independent path/sparse-scalar grader on the original raw data.
    eq=np.einsum('qhn,qvkn->qvkh',A.astype(np.int16),bits.astype(np.int16))%2==b[:,:,None,:]
    both=eq.all(axis=(1,3))
    check(np.array_equal(both,(bits==y[:,:,None,:]).all(axis=(1,3))),'wrong exact parity/all expected truth')
    far=o[:,-1];j=np.arange(len(A))
    dyad=(bits[j,:,:,far]==y[j,:,far][:,:,None]).all(1)
    pp=(bits==y[:,:,None,:]).all(1)
    path=np.take_along_axis(pp,o[:,None,:],axis=-1)
    prefix=np.cumprod(path,axis=-1,dtype=np.int16).sum(-1)
    return dict(pairs=len(A),both_full=both.sum(0).tolist(),both_far=dyad.sum(0).tolist(),
                median_correct_prefix=np.median(prefix,axis=0).tolist(),number_correct_by_distance=path.sum(0).tolist())
def inputs(d0,k=None):
    return {f:d0[f][:k]for f in ('A','b','known')}
