"""Regrade the saved answers independently of the models and trajectory code."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'artifacts/E10'
CRAM=ROOT/'artifacts/E09/cram'
SEEDS=(11,29,53)
DEPTHS=(1,3,6)
SHORT=dict(strm=8,attention=8,pairs=8,cram=192)
CANDIDATES=np.array(list(itertools.product([0,1],repeat=6)),dtype=np.int16)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def enumerate_pins(d,w):
    """Check all 64 completions and score the discrete objective with direct local terms."""
    targets=[]
    margins=[]
    for a,b,h in zip(d['A'],d['b'],d['known']):
        assert (h<0).sum()==6 and (b>=0).sum()==6
        states=np.tile(h.astype(np.int16),(64,1))
        states[:,h<0]=CANDIDATES
        valid=np.ones(64,dtype=bool)
        energy=np.zeros(64)
        for row,rhs in zip(a,b):
            if rhs<0:
                assert not row.any()
                continue
            terms=np.flatnonzero(row)
            assert len(terms)==3
            valid&=np.bitwise_xor.reduce(states[:,terms],axis=1)==rhs
            u=terms[h[terms]<0]
            assert len(u) in (1,2)
            observed=int((h[terms]==1).sum())
            alpha,beta=w[int(rhs),observed+(len(u)-1)*3]
            spin=2*states[:,u]-1
            energy+=alpha*spin.sum(1)
            if len(u)==2:
                energy+=beta*spin[:,0]*spin[:,1]
        assert valid.sum()==1
        targets.append(states[valid][0])
        margins.append(float(energy[~valid].min()-energy[valid][0]))
    return np.array(targets),dict(positive=int((np.array(margins)>1e-8).sum()),
            minimum=min(margins),median=float(np.median(margins)),n=len(targets))


def bootstrap(diff,seed):
    # Formula-paired, within each depth, fixed training/decoder seeds.
    gen=np.random.default_rng(seed)
    n=diff.shape[1]
    boot=[]
    for v in diff:
        ix=gen.integers(n,size=(5000,n))
        boot.append(v[ix].mean(1))
    def summarize(x,z):
        return [float(100*x.mean()),*np.percentile(100*z,[2.5,97.5]).tolist()]
    return dict(pooled=summarize(diff,np.mean(boot,0)),depth=[summarize(x,z) for x,z in zip(diff,boot)])


def certify(folder,n,lock):
    p=OUT/folder
    assert sha(p/'test.npz')==read(p/'bank.json')['sha']
    assert sha(OUT/'comparison/lock.json')==read(p/'bank.json')['locked']
    with np.load(p/'test.npz') as data:
        d={k:data[k] for k in data.files}
    assert d['A'].shape==(3*n,20,16) and len(set(d['ids']))==3*n
    assert np.array_equal(d['pos'].max(1),np.repeat(DEPTHS,n))
    cr=lock['cram']
    assert sha(CRAM/cr['fit_path'])==cr['fit_sha']
    weights=np.array(read(CRAM/cr['fit_path'])['weights']).reshape(2,5,2)
    truth,margin=enumerate_pins(d,weights)
    all_ok={}
    rows={}
    for r in read(p/'scores.json'):
        name,s,cap=r['name'],r['seed'],r['cap']
        f=p/f'{name}-s{s}-c{cap}.npz'
        assert sha(f)==r['sha'] and s in SEEDS
        with np.load(f) as z:
            assert np.array_equal(d['ids'],z['ids']) and z['bits'].shape==(3*n,1,16)
            y=z['bits'][:,0,:]
        assert np.isin(y,[0,1]).all() and ((d['known']==y)|(d['known']<0)).all()
        ok=(y==truth).all(1)
        ix=np.nonzero(d['A'])[2].reshape(3*n,6,3)
        eq=np.bitwise_xor.reduce(y[np.arange(3*n)[:,None,None],ix],2)==d['b'][:,:6]
        assert np.array_equal(ok,eq.all(1)) and int(eq.sum())==r.get('rows',int(eq.sum()))
        cells=ok.reshape(3,n).sum(1).tolist()
        assert r['valid']==int(ok.sum()) and cells==r['cells']
        tag=f'{name}-{cap}'
        assert s not in all_ok.setdefault(tag,{})
        all_ok[tag][s]=ok
        root_ok=((y==truth)|(d['pos']!=1)).all(1)
        rows.setdefault(tag,[]).append(dict(seed=s,cells=cells,valid=int(ok.sum()),
                all_roots=int(root_ok.sum()),continuation_errors=int((root_ok&~ok).sum()),
                equations=int(eq.sum()),seconds=r['seconds']))
    policies={**{k:v['selected'] for k,v in lock.items() if k in ('strm','attention','pairs')},'cram':768}
    assert set(rows)=={f'{k}-{p[k]}' for p in (SHORT,policies) for k in SHORT}
    means={}
    for tag,scores in all_ok.items():
        assert set(scores)==set(SEEDS)
        means[tag]=np.mean([scores[s] for s in SEEDS],axis=0).reshape(3,n)
    pairs={}
    for a,b in [('attention-8','strm-8'),('attention-8','pairs-8'),('attention-8','cram-192'),('cram-768','cram-192')]:
        pairs[f'{a} minus {b}']=bootstrap(means[a]-means[b],6040201)
    return dict(formulas_per_depth=n,margin=margin,rows=rows,paired_pp=pairs)


if __name__=='__main__':
    lock=read(OUT/'comparison/lock.json')
    result={name:certify(name,n,lock) for name,n in [('original',160),('comparison',512)]}
    result['source']=sha(Path(__file__))
    result['lock']=sha(OUT/'comparison/lock.json')
    result['replay_verified']=True
    for cmd in ('evaluate','replay_original'):
        for k in (1,2):
            rows=(OUT/f'{cmd}-{k}.log').read_text().splitlines()
            folder='original' if cmd=='replay_original' else 'comparison'
            assert len(rows)==len(read(OUT/folder/'scores.json'))
    path=OUT/'regrade.json'
    if path.exists():
        assert read(path)==result
    else:
        path.write_text(json.dumps(result,indent=2)+'\n')
    for key in ('original','comparison'):
        print(key,result[key]['margin'])
        for tag,rows in result[key]['rows'].items():
            print(tag,np.sum([r['cells'] for r in rows],axis=0))
