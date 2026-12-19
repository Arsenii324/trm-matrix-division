"""Recompute the local report from saved runs. No model or internet needed."""
import csv, json, statistics, argparse
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def grade(adj,y):
    i,j=np.triu_indices(adj.shape[-1],1)
    return np.isin(y,[0,1,2]).all(-1) & ~((y[...,i]==y[...,j]) & adj[:,i,j].astype(bool)).any(-1)

def verify_pilot(n):
    root=HERE/'pilot'/f'gc{n}_d4'
    meta=json.loads(root.with_suffix('.json').read_text())
    with root.with_suffix('.csv').open(newline='') as fp:
        rows=list(csv.DictReader(fp))
    assert meta['nodes']==n and meta['source']=='random_init' and meta['updates']==len(rows)==32
    assert meta['initial_sha256']!=meta['final_sha256']
    h=[sum(int(r[f'segment_{d}']) for r in rows) for d in range(1,5)]
    assert h==meta['segment_histogram'] and sum(h)==16*32 and min(h)>0
    assert meta['carried_and_verified']==sum(h[1:])
    halted=16
    for i,r in enumerate(rows):
        assert int(r['step'])==i+1 and r['detached']=='True'
        assert int(r['fresh'])==halted==int(r['segment_1'])
        assert int(r['same_latent_checked'])==int(r['continued'])==16-halted
        assert np.isfinite(float(r['total_loss']))
        halted=int(r['halted'])
    assert int(rows[-1]['unique_graphs_so_far'])==meta['train_graphs_used']
    return {k:meta[k] for k in ('parameters','updates','train_graphs_used','train_graphs_available',
                                'segment_histogram','carried_and_verified','training_seconds')}

def collect(n, include_pilot=True, root=HERE.parent):
    C=root/'coloring_disjoint'
    P=root/'graph_coloring'
    size=255 if n==8 else 192
    data=np.load(C/f'data/standard_{n}.npz')
    raw=np.load(C/f'data/gc{n}_train.npy')
    train=np.concatenate([data['train'],data['dev']])
    assert np.array_equal(np.unique(raw,axis=0),np.unique(train,axis=0))
    assert len(train)==len(np.unique(train,axis=0))
    adj=data['test']
    groups=data['test_group']
    alltrain=np.r_[data['train_group'],data['dev_group']]
    unseen=~np.isin(groups,alltrain)
    assert len(adj)==size and len(groups)==len(adj)
    with (C/'scores.csv').open() as fp:
        scores={(r['regime'],r['model'],int(r['seed'])):r for r in csv.DictReader(fp)
                if int(r['vertices'])==n and r['checkpoint']=='final'}
    assert len(scores)==117
    def rate(regime,m):
        f=np.load(C/f'predictions_{regime}_{n}.npz')
        counts=[]
        for seed in [11,29,53]:
            r=scores[regime,m,seed]
            result=grade(adj,f[f'{m}_{seed}_final'])
            assert result.shape==(size,) and int(r['solved'])==result.sum()
            assert int(r['total'])==size and int(r['step'])==960
            counts.append(int(result.sum()))
        return 100*sum(counts)/(size*3)
    small={}
    for m in ['ebr','trm','strm']:
        draw=[rate('draw'+str(i),m) for i in range(1,6)]
        strict=[rate('strict'+str(i),m) for i in range(1,6)]
        small[m.upper()]=dict(standard=rate('standard',m),draw=statistics.mean(draw),draw_sd=statistics.stdev(draw),
                    strict=statistics.mean(strict),strict_sd=statistics.stdev(strict),gap=statistics.mean(draw)-statistics.mean(strict),
                    parameters=int(scores['standard',m,11]['parameters']))
    seen=[]
    ids=[]
    for i in range(1,6):
        d=np.load(C/f'data/draw{i}_{n}.npz')
        s=np.load(C/f'data/strict{i}_{n}.npz')
        assert len(d['train'])==len(s['train'])==(98 if n==8 else 319)
        assert np.array_equal(s['test'],adj) and np.array_equal(d['test'],adj)
        assert np.array_equal(s['test_group'],groups) and np.array_equal(d['test_group'],groups)
        assert not np.isin(s['test_group'],np.r_[s['train_group'],s['dev_group']]).any()
        assert not np.isin(s['train_group'],s['dev_group']).any()
        ids.append(set(s['train_rows']))
        seen.append(int(np.isin(groups,d['train_group']).sum()))
    solved=[]
    examples=[]
    for seed in range(3):
        p=np.load(P/f'predictions_{n}_s{seed}.npz')
        assert np.array_equal(adj,p['adj']) and p['ebr'].shape==(84,size,n)
        assert grade(adj,p['dsatur']).all()
        solved.append(grade(adj,p['ebr']))
        if n==10:
            examples.append(p['ebr'][-1,135].tolist())
    solved=np.stack(solved)
    final=solved[:,-1,:]
    stats=dict(test=size,full_train=len(train),standard_train=len(data['train']),small_train=len(ids[0]),
               common_to_five=len(set.intersection(*ids)),draw_seen=seen,full_train_unseen=np.flatnonzero(unseen).tolist(),
               pretrained=dict(solved=final.sum(1).tolist(),per_segment=solved[:,20::21].sum((0,2)).tolist(),
                               unseen_solved=int(final[:,unseen].sum()),answers=int(final.size),
                               mistakes=np.argwhere(~final).tolist()),compact=small)
    if n==10:
        stats['graph135']=dict(edges=np.argwhere(np.triu(adj[135],1)).tolist(),colors=examples)
        assert stats['pretrained']['mistakes']==[[1,135],[2,135]] and unseen[135]
    if include_pilot: stats['pilot']=verify_pilot(n)
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--without-pilot',action='store_true')
    a=p.parse_args()
    res={n:collect(n,not a.without_pilot) for n in (8,10)}
    for n,item in res.items():
        print(n,item['pretrained'],item.get('pilot'))
        print('EBR compact',item['compact']['EBR'])
    if not a.without_pilot:
        (HERE/'results.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
