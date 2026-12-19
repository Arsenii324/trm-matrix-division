"""E09 invariance, exact routing and energy derivative controls; never fits."""
from hashlib import sha256
from pathlib import Path
import math
import time
import numpy as np
import torch

from net import ROOT,HERE,WIDTH,TRAIN_STEPS,build,graph_tensors,inverse_permuted_inputs,unpack,vendor
from net import require,routing_rms
import sys
sys.path.insert(0,str(ROOT/'experiments/E09/cram'))
from core import raw,put,sha

OUT=ROOT/'artifacts/E09/graph'
SOURCE=ROOT/'artifacts/E07/train.npz'


def fingerprint(state):
    h=sha256()
    for name,p in sorted(state.items()):
        h.update(name.encode()+b'\0')
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def read_obs():
    r=raw(SOURCE)
    s=np.concatenate([np.flatnonzero(r['pos'].max(1)==d)[:32] for d in (1,3,6)])
    return graph_tensors({k:v[s] for k,v in r.items()},'train')


def canonical_stub(method,hard,alpha):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        return build(method,hard,alpha)


def common_alpha(inp):
    z=torch.randn((len(inp.pins),16,WIDTH),generator=torch.Generator().manual_seed(272001))
    rms=[]
    for hard in (False,True):
        m=canonical_stub('ebr',hard,12)
        i=m.head.model.inner
        ids=i.embed_tokens.bind(inp.batch(torch.arange(len(z))))
        x=i.input_embeddings(ids)
        u=i.level.normalize_descent_state(z).requires_grad_(True)
        d=torch.autograd.grad(i.level.energy(u,x,i.cos_sin()).sum(),u)[0]
        rms.append(float(d.square().mean((1,2)).sqrt().median()))
    alpha=.20/float(np.median(rms))
    require(np.isfinite(alpha) and 1<=alpha<=128,'measured common alpha outside safe prototype bracket')
    return alpha,rms


def derivative(hard,alpha,inp):
    m=canonical_stub('ebr',hard,alpha).double()
    i=m.head.model.inner
    e=i.level.energy
    ids=i.embed_tokens.bind(inp.batch(torch.arange(4)))
    ctx=i.input_embeddings(ids).double()
    g=torch.Generator().manual_seed(7319)
    z=torch.randn((4,16,WIDTH),dtype=torch.float64,generator=g).requires_grad_(True)
    dirz=torch.randn(z.shape,dtype=z.dtype,generator=g)
    dirz=dirz/dirz.norm()
    def value(x):
        return e(x,ctx,None).sum()
    p=e.n_head.weight
    dirp=torch.randn(p.shape,dtype=p.dtype,generator=g)
    dirp=dirp/dirp.norm()
    dz=torch.autograd.grad(value(z),z,create_graph=True)[0]
    directional=(dz*dirz).sum()
    dp=torch.autograd.grad(directional,p)[0]
    eps=1e-5
    with torch.no_grad():
        num=float((value(z+eps*dirz)-value(z-eps*dirz))/(2*eps))
        base=p.clone()
    def measure():
        zz=z.detach().clone().requires_grad_(True)
        d=torch.autograd.grad(value(zz),zz)[0]
        return float((d*dirz).sum())
    with torch.no_grad(): p.copy_(base+eps*dirp)
    a=measure()
    with torch.no_grad(): p.copy_(base-eps*dirp)
    b=measure()
    with torch.no_grad(): p.copy_(base)
    fd_mixed=(a-b)/(2*eps)
    an=float((dp*dirp).sum())
    require(abs(float(directional.detach())-num)<1e-8 and abs(an-fd_mixed)<1e-8 and abs(an)>1e-6,
            'energy derivative or mixed-derivative check failed')
    return dict(first=float(directional.detach()),fd_first=num,mixed=an,fd_mixed=fd_mixed)


def runs_same_features(inp,alpha):
    # Deterministic paired model weights; vary only routing mask and compare label-free functional paths.
    receipt={}
    vp=torch.randperm(16,generator=torch.Generator().manual_seed(414))
    fp=torch.tensor([4,1,5,0,3,2])
    pinv=vp.argsort()
    batch=inp.batch(torch.arange(6))
    pinput=inverse_permuted_inputs(inp,vp,fp).batch(torch.arange(6))
    for method in ('strm','ebr'):
        a,b=[canonical_stub(method,h,alpha).eval() for h in (False,True)]
        ah,bh=(fingerprint(m.state_dict()) for m in (a,b))
        require(ah==bh and sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters()),
                'mask changed parameters/initialization')
        for hard,m in [(False,a),(True,b)]:
            if method=='strm':
                A=m(batch,8)[0]
                B=m(pinput,8)[0][:,pinv]
            else:
                i=m.head.model.inner
                z=torch.randn((6,16,WIDTH),generator=torch.Generator().manual_seed(51))
                Y=[]
                for ctx,zz in ((batch,z),(pinput,z[:,vp])):
                    ids=i.embed_tokens.bind(ctx)
                    plan=vendor.SegmentPlan(cycles=6,noise_scale=z.new_tensor(0.),step_size=z.new_tensor(alpha))
                    Y.append(i.rollout(zz,{'inputs':ids},plan,noise=[torch.zeros_like(zz)]*6)[1])
                A,B=Y[0],Y[1][:,pinv]
            delta=float((A-B).abs().max())
            require(delta<2e-5,'permutation symmetry degraded')
            receipt[f'{method}-{hard}']=dict(permutation_max_logit_change=delta,params=sum(p.numel() for p in m.parameters()),
                                           initial_weights_sha=ah)
    return receipt


def routing_control(inp):
    m=canonical_stub('strm',True,12).eval()
    B=4
    x=inp.features[:B]
    p,A,r=unpack(x)
    v=m.pins(p)+m.start
    f=m.rhs(torch.stack((1-r,r),-1))
    out,w=m.block.v_to_f(f,v,A,True,return_weights=True)
    _,dense=m.block.v_to_f(f,v,A,False,return_weights=True)
    require(not bool((w*(~A[:,None])).any()) and bool((dense*(~A[:,None])).any()),
            'edge treatment ineffective')
    _,rev=m.block.f_to_v(v,f,A.transpose(1,2),True,return_weights=True)
    empty=~A.any(1)
    require(bool(empty.any()) and not bool((rev*empty[:,None,:,None]).any()),'empty-neighborhood leaks or missing control')
    cut=A.clone()
    removed=torch.nonzero(cut[0,0],as_tuple=False).flatten()[0]
    cut[0,0,removed]=False
    cut_o,_=m.block.v_to_f(f,v,A,True,return_weights=True,allow_override=cut)
    noop,_=m.block.v_to_f(f,v,A,True,return_weights=True,allow_override=A)
    d=(out-cut_o).detach().abs().sum(-1)
    require(torch.equal(out,noop) and d[0,0]>1e-4 and not d.flatten()[1:].any(),'uncontrolled mask perturbation')
    return dict(nonmember_weight_masked=0.,nonmember_weight_dense=float((dense*(~A[:,None])).sum().detach()),
                no_op_exact=True,cut_local_delta_l1=float(d[0,0]),zero_degree_count=int(empty.sum()))


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    out=OUT/'preflight.json'
    deps={str(f.relative_to(ROOT)):sha(f) for f in (SOURCE,HERE/'net.py',HERE/'preflight.py',
                      HERE.parent/'graph-locked-design.md',ROOT/'artifacts/E09/cram/lock.json')}
    if out.exists():
        from core import read
        p=read(out)
        require(p['source_sha256']==deps,'do not overwrite existing graph preflight')
    else:
        o=time.monotonic()
        input_rms=torch.randn((7,13,32),generator=torch.Generator().manual_seed(7))
        require(torch.equal(routing_rms(input_rms),vendor.rms_norm(input_rms,1e-5)),
                'native float32 RMS changed')
        inp=read_obs()
        alpha,rms=common_alpha(inp)
        p=dict(alpha=alpha,rms_per_route=rms,target_initial_rms=.20,source_sha256=deps,
               route_control=routing_control(inp),numerics={str(h):derivative(h,alpha,inp) for h in (False,True)},
               forward=runs_same_features(inp,alpha),time_s=time.monotonic()-o)
        put(out,p)
    print(p,flush=True)


if __name__=='__main__':
    main()
