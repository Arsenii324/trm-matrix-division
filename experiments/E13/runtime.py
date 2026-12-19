"""Interleaved exact checkpoint timing. Reads E10 provenance, writes only E13 raw accounting."""
from pathlib import Path
import hashlib, json, os, platform, random, re, subprocess, sys, time
from statistics import median

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'artifacts/E13'
MAC_START=time.monotonic()
sys.path.insert(0,str(ROOT/'experiments/E10'))
import evaluate as e
T=e.torch
N=e.np
T.set_num_interop_threads(1)
NAMES=('strm','pairs')
CAP=dict(strm=12,pairs=16)
SEEDS=tuple(e.SEEDS)
def need(p,msg):
    if not p: raise ValueError(msg)
def dump(p,d):
    with p.open('x') as x:json.dump(d,x,indent=2,allow_nan=False);x.write('\n')
def sha_bytes(x):return hashlib.sha256(x).hexdigest()
def headroom():
    x=e.fit.guard()
    q=subprocess.run(['/usr/bin/top','-l','2','-s','1','-n','0'],capture_output=True,check=True,text=True,timeout=8).stdout
    v=[float(y) for y in re.findall(r'([\d.]+)% idle',q)]
    x['last_idle_pct']=v[-1] if v else None
    need(len(v)==2 and not x['force_pause'] and x['memory_free_pct']>=24 and
         x['last_idle_pct']>=22 and time.monotonic()-MAC_START<138,'performance benchmark declined: '+str(x))
    return x
def normalized(a):return tuple(sorted([a['seed'],a['cap']]))
def main():
    need(platform.system()=='Darwin' and platform.machine()=='arm64' and T.get_num_threads()==T.get_num_interop_threads()==1,'wrong Mac CPU runtime')
    need(not (OUT/'raw.json').exists(),'results already sealed')
    h=[headroom(),headroom()]
    L=e.read(e.DEST/'lock.json')
    d=e.raw(e.DEST/'test.npz')
    receipt=e.read(e.DEST/'bank.json')
    need(receipt['locked']==e.sha(e.DEST/'lock.json') and receipt['sha']==e.sha(e.DEST/'test.npz') and
         L['sha']=={str(p.relative_to(ROOT)):e.sha(p) for p in e.SOURCES},'E10 source or test bank changed')
    need(tuple(d['A'].shape)==(1536,20,16) and len(N.unique(d['ids']))==1536 and all(L[n]['selected']==CAP[n] for n in NAMES),
         'locked E10 geometry or preselected caps changed')
    s10={(p['name'],p['seed'],p['cap']):p for p in e.read(e.DEST/'scores.json')}
    inp=e.graph_tensors(d,'test')
    layers, expected, models, modelmeta = {},{},{},{}
    for seed in SEEDS:
        for name in NAMES:
            m,alpha,_,meta=e.load(name,seed);m.eval()
            need(L[f'{name}-{seed}']==meta,'fit selection drifted')
            f=e.DEST/f'{name}-s{seed}-c{CAP[name]}.npz'
            need(e.sha(f)==s10[(name,seed,CAP[name])]['sha'],'published raw result differs')
            with N.load(f,allow_pickle=False) as a:
                need(N.array_equal(d['ids'],a['ids']),'recorded formula IDs drifted')
                bits=a['bits']
            yh=bits[:,0]; h0=d['known']
            eq=N.einsum('nrv,nv->nr',d['A'][:,:6].astype('int16'),yh)%2
            q=(eq==d['b'][:,:6]).all(axis=1)&((h0<0)|(h0==yh)).all(axis=1)
            need(int(q.sum())==s10[(name,seed,CAP[name])]['valid'],'independent pins/rows regrade failed')
            expected[(name,seed)]=bits
            models[(name,seed)]=(m,alpha)
            modelmeta[f'{name}-{seed}']=meta|{'correct':int(q.sum()),'reference_sha':e.sha(f)}
    starts={seed:[] for seed in SEEDS}
    for seed in SEEDS:
        for j in range(len(d['ids'])//64):
            g=T.Generator().manual_seed(e.fit.step_rng(seed,j))
            z=T.randn((64,16,32),generator=g)
            starts[seed].append(z)
    def native(name,seed):
        m,a=models[(name,seed)]
        p=e.inference(m,'strm' if name=='strm' else 'ebr',inp,seed,CAP[name],a,1)
        need(N.array_equal(p['bits'],expected[(name,seed)]),'bit replay drifted')
        digests=[] if name=='strm' else [sha_bytes(t.numpy().tobytes()) for t in starts[seed]]
        need(digests==p['start_sha256'],'native Gaussian stream drifted')
        return float(p['seconds'])
    with T.no_grad():
        for seed in SEEDS:
            for name in NAMES:native(name,seed)
    data=[]; logs=[]
    order = {s: [False]*4+[True]*4 for s in SEEDS}
    for seed in SEEDS:random.Random(130001+seed).shuffle(order[seed])
    for j in range(8):
        if j in (0,3,6):h.append(headroom())
        seeds=list(SEEDS);random.Random(130023+j).shuffle(seeds)
        for seed in seeds:
            seq=NAMES[::-1] if order[seed][j] else NAMES
            dt={name:native(name,seed) for name in seq}
            data.append(dict(sweep=j,seed=seed,order=seq,time_seconds=dt,speedup=dt['strm']/dt['pairs']))
    chosen=[layer*512+(i*61+13)%512 for layer in range(3) for i in range(8)]
    need(len(set(chosen))==24 and all(e.geometry(d['A'][chosen],d['b'][chosen],d['known'][chosen]).max(1)==N.repeat([1,3,6],8)),
         'online timing strata drifted')
    @T.no_grad()
    def single(name,seed,k):
        m,alpha=models[(name,seed)]
        ix=T.as_tensor([k])
        z0=starts[seed][k//64][k%64:k%64+1]
        t=time.perf_counter()
        batch=inp.batch(ix)
        if name=='strm':
            y=m(batch,CAP[name])[0].argmax(-1)
        else:
            inner=m.head.model.inner
            ids=inner.embed_tokens.bind(batch)
            p=e.net.vendor.SegmentPlan(cycles=CAP[name],noise_scale=z0.new_tensor(0.),step_size=z0.new_tensor(alpha))
            _,lg,_,_=inner.rollout(z0,{'inputs':ids},p,noise=[T.zeros_like(z0)]*CAP[name])
            y=lg.argmax(-1)
        actual=T.where(batch.pins>=0,batch.pins,y).byte().numpy()[0]
        elapsed=time.perf_counter()-t
        return float(elapsed),bool(N.array_equal(actual,expected[(name,seed)][k,0]))
    negatives=[]
    for seed in SEEDS:
        for name in NAMES:single(name,seed,chosen[0])
    for j in range(4):
        h.append(headroom())
        jobs=[(s,k) for s in SEEDS for k in chosen]
        random.Random(130053+j).shuffle(jobs)
        rev={(s,k):(j+idx)%2 for idx,(s,k) in enumerate([(s,k) for s in SEEDS for k in chosen])}
        for seed,k in jobs:
            method=NAMES[::-1] if rev[(seed,k)] else NAMES
            obs={n:single(n,seed,k) for n in method}
            for n,(dt,match) in obs.items():
                logs.append(dict(sweep=j,row=k,case=str(d['ids'][k]),seed=seed,method=n,time_seconds=dt,position=method.index(n),same_bits=match))
                if not match:negatives.append((n,seed,k))
    strict={str(seed):sum(x['speedup']>1 for x in data if x['seed']==seed) for seed in SEEDS}
    report=dict(method_caps=CAP,bank=receipt,records=modelmeta,fit_method_sha=e.sha(Path(e.fit.__file__)),
      source_sha=e.sha(Path(__file__)),plan_sha=e.sha(HERE/'plan.md'),seeds=SEEDS,batch_sweeps=data,
      one_form_timings=logs,one_form_changed_bits=negatives,batch_pairs_faster_per_seed=strict,
      timer_seconds_total=time.monotonic()-MAC_START,cpu_samples=h,Torch=str(T.__version__),python=platform.python_version(),
      numpy=N.__version__,platform=platform.platform(),serial_threads=T.get_num_threads(),
      speedup_ratio='STRM seconds / pair EBR seconds; same eval, included check of original bits outside timer')
    dump(OUT/'raw.json',report)
    for s,k in strict.items():
        here=[x for x in data if str(x['seed'])==s]
        print('batch',s,k,[round(median([x['time_seconds'][n] for x in here]),4) for n in NAMES],
              round(median([x['speedup'] for x in here]),3))
    for n in NAMES:
        a=[row['time_seconds']*1000 for row in logs if row['method']==n]
        print('one item',n,[round(x,3) for x in N.quantile(a,[.5,.9])])
    print('one-item bit mismatches',len(negatives),'total',len(logs),'elapsed',report['timer_seconds_total'])
if __name__=='__main__':main()
