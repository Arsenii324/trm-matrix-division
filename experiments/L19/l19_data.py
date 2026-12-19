"""Private finite singly-rooted pinned path inputs; releases final data only after exact policy lock."""
from pathlib import Path
from hashlib import sha256
import argparse, sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];OUT=ROOT/'artifacts/L19'; E18=ROOT/'experiments/E18'
sys.path.insert(0,str(E18))
import bench_bank as b
from bench_bank import check,read,sha,put,savez
N=145; TRAIN=(6,12,24); DEV=(6,12,18,24,30,36,48,60,72)
TEST=(6,12,18,24,30,36,42,48,54,60,64,66,72)
PLANS={'train':(TRAIN,768,19236101),'dev':(DEV,20,27846619),'held':(TEST,48,91327015)}
BASE_K=(8,16,24,32,48,64,96,128,160)
EXPOSURE_H=(6,12,18,24,36,48,72);COMPACT_H=(12,24,36,48,60,72)
KEYS_FULL=('A','b','known','truth','order','root','ids','skeleton','named')
def caps(h):
    return tuple(sorted(set(BASE_K)|(set([2*h]))))
def named(a,p):
    # Absolute active variable labels are binding, but inactive zero columns and row order are not.
    # Record known/free status for every active site. Each row is an unordered triple.
    rows=sorted(tuple((int(j),int(p[j]<0))for j in np.flatnonzero(row))for row in a)
    return sha256(repr(rows).encode()).hexdigest()
def earlier(h):
    out=set();sources={}
    src=ROOT/f'artifacts/E11/wider-H12-H24-H64/H{h}-inputs.npz'
    if src.is_file():
        with np.load(src,allow_pickle=False) as t:
            out.update(named(a,p) for a,p in zip(t['A'],t['known'],strict=True))
        sources[str(src.relative_to(ROOT))]=sha(src)
    if h==6:
        for src in (ROOT/'artifacts/E11/bank.npz',ROOT/'artifacts/E11/length-matched/bank.npz'):
            if src.is_file():
                with np.load(src,allow_pickle=False) as t:
                    p=t['known'];p=p[:,0] if p.ndim==3 else p
                    out.update(named(a,p1) for a,p1 in zip(t['A'][:,:6],p,strict=True))
                sources[str(src.relative_to(ROOT))]=sha(src)
    for sp in ('train','dev','held'):
        src=ROOT/f'artifacts/E18/data/{sp}-H{h}.npz'
        if src.is_file():
            with np.load(src,allow_pickle=False) as t:
                out.update(named(a,p) for a,p in zip(t['A'],t['known'],strict=True))
            sources[str(src.relative_to(ROOT))]=sha(src)
    return out,sources
def tiny(h,q,seed,blocked):
    r=np.random.default_rng(seed)
    # E18 raw generator and clause permutation exactly; new ambient dimensions and key policy.
    for i in range(10):
        d=b.make(h,q,int(r.integers(1<<63)),set(),n=N)
        k=np.array([named(a,p) for a,p in zip(d['A'],d['known'],strict=True)])
        if len(set(k))==q and not set(k).intersection(blocked):break
    else: raise SystemExit('L19 named overlap exhaustion')
    b.validate(h,d,q,allow_padding=True)
    check(int((d['A'].sum(1)==0).sum())==q*(N-2*h-1),'wrong dummy known slots')
    check((d['known'][d['A'].sum(1)==0]>=0).all(),'padding should not add free variables')
    return d|{'named':k}
def one_role(sp):
    p=OUT/'data';p.mkdir(parents=True,exist_ok=True)
    spec=p/'registration.json'; hold=sp=='held'
    if hold:
        gate=OUT/'selection.json'
        check(spec.is_file() and gate.is_file(),'refusing to build hold before selector')
        terms=read(gate)
        check(terms['preheld_data_seal']==sha(spec) and terms['not_materialized_before_policy'] is True,'bad held covenant')
        for q in terms['terminal_receipts'].values():
            check(sha(OUT/q['receipt'])==q['sha'],'terminal fit receipt changed')
    if spec.is_file():
        r=read(spec)
        check(r['generator_sha']==sha(Path(__file__)) and r['plan_sha']==sha(HERE/'plan.md'),'data protocol changed')
    else:
        r={'generator_sha':sha(Path(__file__)),'plan_sha':sha(HERE/'plan.md'),'N':N,
           'plans':PLANS,'first_held_depends_on_selector':True,'development':{}}
    manifest={}
    hh,nn,seed=PLANS[sp]
    for h in hh:
        blocked,source=earlier(h)
        for before in (() if sp=='train'else (('train',) if sp=='dev' else ('train','dev'))):
            if h not in PLANS[before][0]:continue
            pp=p/f'{before}-H{h}.npz'
            check(sha(pp)==r['development'][before][str(h)]['sha'],'locked fit input drift')
            with np.load(pp,allow_pickle=False) as future: top=set(future['named'].tolist())
            check(blocked.isdisjoint(top),'overlap before draw not allowed')
            blocked.update(top)
        f=p/f'{sp}-H{h}.npz'
        d=tiny(h,nn,seed+h,blocked)
        if f.is_file():
            with np.load(f,allow_pickle=False) as q:
                check(set(q.files)==set(d) and all(np.array_equal(q[k],d[k])for k in q.files),'prior raw data drift')
        else:savez(f,**d)
        manifest[str(h)]={'sha':sha(f),'pairs':nn,'ambient':N,'active':2*h+1,'excluded':len(blocked),'earlier_allowlist':source}
    if not hold:
        r['development'][sp]=manifest
        if not spec.exists() or 'dev' not in read(spec)['development']:
            put(spec,r)
        else:check(read(spec)==r,'locked train/dev receipts differ')
    else:
        leaf=p/'held-receipt.json'
        result={'preheld_data_seal':sha(spec),'selector_sha':sha(gate),'manifest':manifest}
        if leaf.exists():check(read(leaf)==result,'previous held release changed')
        else:put(leaf,result)
    print(sp,{h:(v['pairs'],v['sha'][:12])for h,v in manifest.items()},flush=True)
def load(sp,h):
    p=OUT/'data';f=p/f'{sp}-H{h}.npz';r=read(p/'registration.json')
    if sp=='held':
        s=read(p/'held-receipt.json')
        check(s['preheld_data_seal']==sha(p/'registration.json') and s['selector_sha']==sha(OUT/'selection.json'),'held data binding')
        m=s['manifest']
    else:
        check(sp in ('dev','train'),'unexpected split')
        m=r['development'][sp]
    check(sha(f)==m[str(h)]['sha'],'locked panel not identical')
    with np.load(f,allow_pickle=False) as z:
        check(set(z.files)==set(KEYS_FULL),'archive keys changed')
        return dict(z)
def standalone():
    p=argparse.ArgumentParser()
    p.add_argument('role',choices=tuple(PLANS))
    one_role(p.parse_args().role)
if __name__=='__main__':standalone()
