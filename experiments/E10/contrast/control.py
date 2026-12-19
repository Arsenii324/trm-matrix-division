from pathlib import Path
import sys
import json
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import arms
from arms import fit,net,read,sha
ROOT=arms.OUT
OUT=ROOT/'contrast'
ORIGINAL=('tag','clamp','clampfast')
ALPHA=arms.ARMS['clamp'][2]
ARMS={
    'standard':('attn',1.,ALPHA,.0014,3),
    'strong':('clamp',4.,ALPHA,.0014,3),
    'largerstep':('clamp',4.,64,.0014,3),
    'largerlr':('clamp',4.,ALPHA,.003,3),
    'free':('attn',4.,64,.003,3)}
arms.ARMS.update(ARMS)
arms.OUT=OUT
arms.DEPS=arms.DEPS+[Path(__file__)]


def path(k):
    return (ROOT if k in ORIGINAL else OUT)/k/'ebr-masked-s11'


def audit():
    signatures=set()
    results=[]
    for k in (*ORIGINAL,*ARMS):
        p=path(k)
        r=read(p/'dev-800.json')
        assert r['checkpoint_sha']==sha(p/'800.pt') and r['prediction_sha']==sha(p/'dev-800.npz')
        meta=torch.load(p/'800.pt',map_location='cpu',weights_only=True)['provenance']
        signatures.add(tuple(meta[a] for a in ('initial_sha','index_batch_sha','train_sha','dev_sha')))
        n=[r['counts'][str(d)]['whole'] for d in (1,3,6)]
        results.append(dict(key=k,config=arms.ARMS[k],valid=n,total=sum(n),fit_s=r['fit_s']))
    assert len(signatures)==1
    fit.put(OUT/'results.json',dict(signatures=next(iter(signatures)),results=results))
    for r in results:
        print(r['key'],r['valid'],r['total'])


if __name__=='__main__':
    torch.set_num_threads(1)
    if len(sys.argv)>1:
        arms.train(sys.argv[1],11,800)
    else:
        audit()
