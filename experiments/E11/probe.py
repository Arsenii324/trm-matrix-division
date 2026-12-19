"""One changed RHS, common initial states, fixed E10 weights, original graph operations."""
from pathlib import Path
import sys
import random
import time
import itertools
import json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'E10'))
import evaluate as e
from evaluate import net,fit,torch,np,read,sha,put,CRAM,SEEDS,ROOT,graph_tensors
OUT=ROOT/'artifacts/E11'
CAPS=tuple(range(1,17))+(24,32)
SOURCES=(*e.SOURCES,Path(__file__).resolve(),HERE/'plan.md')
REGIMES=[(6,False,512),(6,True,512),(3,False,256)]


def make_bank():
    rng=random.Random(191101)
    blocked=set()
    for path in e.core.old_paths()+[CRAM/'dev.npz',CRAM/'held.npz']:
        with np.load(path) as a:
            blocked.update(e.key(x,y,z) for x,y,z in zip(a['A'],a['b'],a['known']))
    rows=[]
    for group,(depth,shared,n) in enumerate(REGIMES):
        for i in range(n):
            while True:
                A,b,h,y=e.generate(rng,depth)
                if bool((A[:,h>=0].sum(0)>1).any())!=shared:
                    continue
                groups=[set(np.flatnonzero(row & (h<0))) for row in A[:6]]
                root=next(j for j,g in enumerate(groups) if len(g)==1)
                path=list(groups[root])
                while len(path)<depth:
                    adj=[g-{path[-1]} for g in groups if path[-1] in g and len(g)==2 and not (set(path[:-1])&g)]
                    assert len(adj)==1 and len(adj[0])==1
                    path.append(next(iter(adj[0])))
                assert len(set(path))==depth
                second=b.copy()
                second[root]^=1
                alt=y.copy()
                alt[path]^=1
                assert ((A[:6]@alt)%2==second[:6]).all() and ((A[:6]@y)%2==b[:6]).all()
                assert ((h<0)|((h==alt)&(h==y))).all()
                ids=[e.key(A,rhs,h) for rhs in (b,second)]
                if blocked.isdisjoint(ids):
                    blocked.update(ids)
                    break
            extra=sorted(set(np.flatnonzero(h<0))-set(path))
            rows.append((A,np.stack([b,second]),h,np.stack([y,alt]),path+extra,group,ids))
    d={k:np.stack(a) for k,a in zip(['A','b','known','truth','order','group','ids'],zip(*rows))}
    assert len(np.unique(d['ids']))==2*len(rows)
    positions=e.geometry(d['A'],d['b'][:,0],d['known'])
    steps=np.take_along_axis(positions,d['order'],axis=1)
    assert (steps[:1024]==np.arange(1,7)).all() and (steps[1024:,:3]==np.arange(1,4)).all()
    return d


def checkpoint(name,s):
    if name=='strm':
        return e.load(name,s)
    parent=e.OUT if name=='attention' else e.OUT/'pairs'
    recipe=read(parent/'selection.json')
    tag=recipe['arm']
    assert recipe['steps']==12800 and tag==('clampfast' if name=='attention' else 'high')
    folder=parent/tag/f'ebr-masked-s{s}'
    p=folder/'12800.pt'
    assert sha(p)==read(folder/'dev-12800.json')['checkpoint_sha']
    m=(e.build_attention if name=='attention' else e.context.make)(tag)
    dto=torch.load(p,map_location='cpu',weights_only=True)
    assert dto['provenance']['seed']==s and dto['step']==12800
    m.load_state_dict(dto['state'],strict=True)
    return m,e.arms.ARMS[tag][2],None,dict(weights=sha(p))


@torch.no_grad()
def track(m,name,x,s,alpha):
    m.eval()
    margins=[]
    start=time.monotonic()
    for j,ix in enumerate(torch.arange(len(x.pins)).split(64)):
        batch=x.batch(ix)
        trace=[]
        if name=='strm':
            def keep(module,args,result):
                zz=result[0]
                z=trace[-1] if trace else m.start.expand_as(zz)
                trace.append(z+m.rates[None,None]*(zz-z))
            hook=m.block.register_forward_hook(keep)
            try:
                final=m(batch,32)[0]
            finally:
                hook.remove()
            decode=lambda z:m.read(net.vendor.rms_norm(z[...,m.width//2:],1e-5))
        else:
            inner=m.head.model.inner
            tok=inner.embed_tokens.bind(batch)
            gen=torch.Generator().manual_seed(fit.step_rng(s,j))
            z0=torch.randn((len(tok),16,32),generator=gen)
            plan=net.vendor.SegmentPlan(cycles=32,noise_scale=z0.new_tensor(0.),step_size=z0.new_tensor(alpha))
            hook=inner.level.register_forward_hook(lambda mod,args,result:trace.append(result))
            try:
                _,final,_,_=inner.rollout(z0,{'inputs':tok},plan,noise=[torch.zeros_like(z0)]*32)
            finally:
                hook.remove()
            decode=inner.decode
        assert len(trace)==32
        logits=torch.stack([decode(trace[t-1]) for t in CAPS],1)
        assert torch.equal(final,logits[:,-1]) and torch.isfinite(logits).all()
        margins.append((logits[...,1]-logits[...,0]).numpy())
    elapsed=time.monotonic()-start
    return np.concatenate(margins),elapsed


def run(name,s):
    p=OUT/'bank.npz'
    with np.load(p) as raw:
        data={k:raw[k] for k in raw.files}
    m,alpha,_,meta=checkpoint(name,s)
    both=[]
    times=[]
    for a in range(2):
        x=graph_tensors({k:data[k] for k in ('A','known')}|dict(b=data['b'][:,a]),'test')
        values,seconds=track(m,name,x,s,alpha)
        times.append(seconds)
        # Exact prefix equivalence to the unmodified cap-8 evaluator with one common start.
        ordinary=fit.inference(m,'strm' if name=='strm' else 'ebr',x,s,8,alpha,1)['bits'][:,0]
        expected=np.where(data['known']<0,values[:,7]>0,data['known'])
        assert np.array_equal(ordinary,expected)
        both.append(values)
    f=OUT/f'{name}-{s}.npz'
    preds=np.stack(both,1)
    if f.exists():
        with np.load(f) as z:
            assert np.array_equal(z['margin'],preds) and np.array_equal(z['ids'],data['ids'])
    else:
        e.npz(f,margin=preds,ids=data['ids'])
        put(f.with_suffix('.json'),dict(model=name,seed=s,checkpoint=meta['weights'],caps=CAPS,
                elapsed=times,raw=sha(f),bank=sha(p),source={str(k.relative_to(ROOT)):sha(k) for k in SOURCES}))
    print(name,s,times,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='bank':
        d=make_bank()
        p=OUT/'bank.npz'
        if p.exists():
            with np.load(p) as existing:
                assert all(np.array_equal(d[k],existing[k]) for k in d)
        else:
            e.npz(p,**d)
        print(sha(p))
    else:
        for s in map(int,sys.argv[1:]):
            for name in e.ARMS:
                run(name,s)
