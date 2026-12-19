"""Finite fixed-length pinned path data only. Formulas use each supplied pin once."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
OUT=PROJECT/'artifacts/E18'
HSET=(12,24,64)
COUNT={'train':768,'dev':48,'held':192}
BASE = {p: int(os.environ["E18_" + p.upper() + "_BANK_SEED"]) for p in COUNT}
OLD={12:'',24:'',64:''}
def check(ok,why):
    if not ok: raise ValueError(why)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(a):
    return hashlib.sha256(a).hexdigest()
def put(path,data):
    temp=path.with_name(path.name+f'.{os.getpid()}.part')
    with temp.open('x') as x:
        x.write(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n');x.flush();os.fsync(x.fileno())
    os.replace(temp,path)
def read(p):
    return json.loads(p.read_text())
def savez(p,**arrays):
    temp=p.with_name(p.name+f'.{os.getpid()}.part')
    with temp.open('xb') as x:
        np.savez_compressed(x,**arrays);x.flush();os.fsync(x.fileno())
    os.replace(temp,p)
def key(a,b,p):
    source=[len(p).to_bytes(4,'little'),len(a).to_bytes(4,'little'),p.tobytes()]
    for row,v in sorted((bytes(row),int(v)) for row,v in zip(a,b,strict=True)):
        source.extend((row,bytes([v])))
    return digest(b''.join(source))
def skeleton(a,p):
    return key(a,np.zeros(len(a),np.int8),(p<0).astype(np.int8))
def previous(H):
    f=PROJECT/f'artifacts/E11/wider-H12-H24-H64/H{H}-inputs.npz'
    if f.is_file():
        with np.load(f,allow_pickle=False) as z:
            p=set(z['skeleton_sha'].tolist())
        check(len(p)==64,'old geometry roster')
        return p,sha(f)
    # A portable run must use the exact frozen old structural-key roster.
    f=OUT/'old-skeletons.json'
    row=read(f)[str(H)]
    check(len(set(row['keys']))==64,'portable old keys')
    return set(row['keys']),row['original_sha']
def make(H,N,seed,blocked,n=None):
    n=n or 2*H+1
    r=np.random.default_rng(seed)
    rows=[]
    for i in range(N):
        for _try in range(1000):
            order=r.permutation(n)
            free,pin=order[:H],order[H:]
            A=np.zeros((H,n),np.int8)
            A[0,[free[0],pin[0],pin[1]]]=1
            A[np.arange(1,H),free[:-1]]=1
            A[np.arange(1,H),free[1:]]=1
            A[np.arange(1,H),pin[2:H+1]]=1
            rp=r.permutation(H); A=A[rp]
            root=int(np.flatnonzero(rp==0)[0])
            truth=r.integers(0,2,n,dtype=np.int8); obs=truth.copy();obs[free]=-1
            K=skeleton(A,obs)
            if K not in blocked: break
        else: raise RuntimeError('unable to draw disjoint named pinned-path geometry')
        blocked.add(K)
        rhs=(A.astype(np.int16) @ truth % 2).astype(np.int8)
        alt=rhs.copy(); alt[root]^=1
        flipped=truth.copy(); flipped[free]^=1
        rows.append((A,np.stack([rhs,alt]),obs,np.stack([truth,flipped]),free,root,[key(A,b,obs) for b in (rhs,alt)],K))
    d={k:np.stack(v) for k,v in zip(('A','b','known','truth','order','root','ids','skeleton'),zip(*rows,strict=True),strict=True)}
    return d
def validate(h,d,N,*,allow_padding=False):
    a,b,p,y,o,roots,ids,z=(d[t] for t in ('A','b','known','truth','order','root','ids','skeleton'))
    n=p.shape[-1]
    check(n==2*h+1 or (allow_padding and n>=2*h+1),'width')
    check((a.shape,b.shape,p.shape,y.shape,o.shape,roots.shape,ids.shape,z.shape)==
          ((N,h,n),(N,2,h),(N,n),(N,2,n),(N,h),(N,),(N,2),(N,)),'all dataset shapes')
    check(np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all() and np.isin(p,[-1,0,1]).all() and np.isin(y,[0,1]).all(),'raw value encoding')
    check((a.sum(-1)==3).all() and ((p<0).sum(-1)==h).all(),'arity or unknown count')
    old=a.sum(1)[p>=0]
    check((old<=1).all() and old.sum()==N*(h+1) and (allow_padding or (old==1).all()),'pin reused')
    check(len(set(z.tolist()))==N and len(set(ids.ravel().tolist()))==2*N,'non-unique geometry or input')
    check(np.array_equal(y[:,0]!=y[:,1],p<0) and ((p[:,None]<0)|(y==p[:,None])).all(),'paired truth difference')
    check(np.array_equal((a.astype(np.int16)@y.transpose(0,2,1)%2).transpose(0,2,1),b),'witness mismatch')
    for i in range(N):
        check(np.array_equal(np.flatnonzero(b[i,0]!=b[i,1]),[roots[i]]),'not unique root edit')
        # Site set of each row must occur once, and must be precisely its claimed chain predecessor/successor.
        sites=[tuple(np.flatnonzero(row & (p[i]<0))) for row in a[i]]
        order=o[i].tolist()
        required=[(order[0],)]+[tuple(sorted(pair)) for pair in zip(order[:-1],order[1:],strict=True)]
        check(len(set(order))==h and set(sites)==set(required) and sites[roots[i]]==tuple(required[0]),'not a path')
        check(skeleton(a[i],p[i])==z[i] and all(key(a[i],b[i,v],p[i])==ids[i,v] for v in (0,1)),'digest mismatch')
    return d
def stage(sp):
    p=OUT/'data'; p.mkdir(parents=True,exist_ok=True)
    spec=p/'registration.json'; hold=sp=='held'
    if hold:
        gate=OUT/'selection.json'
        check(spec.is_file() and gate.is_file(),'cannot open final inputs before dev selection is sealed')
        lock=read(gate)
        check(lock['registration']==sha(spec) and lock['no_held_inputs_before_choices'] is True,'unbound held selection')
        for q in lock['terminal_dev_receipts'].values():
            check(sha(OUT/q['path'])==q['sha'],'terminal dev receipts changed')
    if spec.exists():
        r=read(spec)
        check(r['generator_sha']==sha(Path(__file__)) and r['plan_sha']==sha(HERE/'plan.md'),'data protocol changed')
    else:
        r={'generator_sha':sha(Path(__file__)),'plan_sha':sha(HERE/'plan.md'),'base':BASE,'count':COUNT,
           'lengths':HSET,'held_initially_not_materialized':True,'development_only':{},'prior_same_shape_exclusion':{}}
    manifest={}
    for H in HSET:
        blocked,old_sha=previous(H)
        r['prior_same_shape_exclusion'][str(H)]=old_sha
        for split in (('train','dev') if hold else (('train',) if sp=='dev' else ())):
            prior=p/f'{split}-H{H}.npz'
            check(sha(prior)==r['development_only'][split][str(H)]['sha'],'locked source data changed')
            with np.load(prior,allow_pickle=False) as w:
                prior_set=set(w['skeleton'].tolist())
            check(blocked.isdisjoint(prior_set),'duplicate across prior role')
            blocked.update(prior_set)
        f=p/f'{sp}-H{H}.npz'
        rows=validate(H,make(H,COUNT[sp],BASE[sp]+H,blocked),COUNT[sp])
        if f.exists():
            with np.load(f,allow_pickle=False) as old:
                check(set(old.files)==set(rows) and all(np.array_equal(rows[k],old[k]) for k in rows),'split replay mismatch')
        else:
            savez(f,**rows)
        manifest[str(H)]={'sha':sha(f),'n':2*H+1,'n_pairs':COUNT[sp],'prior_exclusions':len(blocked)-COUNT[sp]}
    if not hold:
        r['development_only'][sp]=manifest
        if not spec.exists() or 'dev' not in read(spec)['development_only']:
            put(spec,r)
        else:
            check(read(spec)==r,'locked development registration changed')
    else:
        held=p/'held-receipt.json'
        release={'registration':sha(spec),'selector_sha':sha(gate),'manifest':manifest}
        if held.is_file(): check(read(held)==release,'held release changed')
        else:put(held,release)
    print(sp,manifest,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('role',choices=('train','dev','held'))
    stage(a.parse_args().role)
