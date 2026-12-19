"""Verify saved 16-site, six-unknown, fully fixed educational benchmark outputs."""
import csv,hashlib,itertools,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
G=tuple(range(1,17))+(24,32,48,64,96,128)
V=('chain','random')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
 with np.load(p,allow_pickle=False)as f:return {k:f[k]for k in f.files}
def require(z,why):
 if not z:raise ValueError(why)
manifest=json.loads((P/'SHA256-MANIFEST.json').read_text())
for path,v in manifest.items():
 p=(P/path).resolve()
 require(p.is_relative_to(P)and p.stat().st_size==v['bytes']and sha(p)==v['sha256'],'public evidence digest mismatch')
data={}
for v in V:
 d=load(P/f'fixtures/{v}.npz');y=load(P/f'fixtures/{v}-labels.npz')
 require(set(d)=={'A','b','known','ids','pos'}and set(y)=={'y','ids'}and np.array_equal(d['ids'],y['ids']),'panel wire')
 a,b,k,t=d['A'],d['b'],d['known'],y['y']
 require(a.shape==(1536,20,16)and b.shape==(1536,20)and k.shape==t.shape==(1536,16)and
         len(set(d['ids'].tolist()))==1536,'fixed finite cohort')
 require(np.isin(a,(0,1)).all()and not a[:,6:].any()and (a[:,:6].sum(2)==3).all()and
         np.isin(b[:,:6],(0,1)).all()and (b[:,6:]==-1).all(),'exactly six ternary rows')
 require(np.isin(k,(-1,0,1)).all()and ((k==-1).sum(1)==6).all()and np.isin(t,(0,1)).all()and
         ((k==-1)|(k==t)).all(),'exactly ten pinned true values')
 require((((a[:,:6]*t[:,None]).sum(2)&1)==b[:,:6]).all(),'gold fails literal input')
 data[v]=(d,t)
require(np.array_equal(data['chain'][0]['known'],data['random'][0]['known'])and
        np.array_equal(data['chain'][1],data['random'][1]),'companion matched bits/teacher changed')
cnt={}
for a,v in itertools.product(V,V):
 (d,y)=data[v]
 w=load(P/f'traces/{a}-fit__{v}-test.npz');x=w['bits'];k=d['known']
 require(np.array_equal(d['ids'],w['ids'])and tuple(w['K'])==G and x.shape==(1536,22,16)and np.isin(x,(0,1)).all(),'native raw wire')
 require(((k[:,None]==-1)|(k[:,None]==x)).all(),'emitted word changes given bit')
 premise=((d['A'][:,None,:6]*x[:,:,None]).sum(-1)&1)==d['b'][:,None,:6]
 exact=(x==y[:,None]).all(-1)
 require(np.array_equal(exact,premise.all(-1)),'literal six rows and target exact mismatch')
 cnt[a,v]=exact.sum(0).tolist()
with (P/'results/exact_by_K.csv').open()as f:
 r=list(csv.DictReader(f))
require(len(r)==22 and [int(v['K'])for v in r]==list(G),'official K profile mismatch')
for j,v in enumerate(r):
 for a,b in itertools.product(V,V):
  require(int(v[f'{a}_fit_{b}_test'])==cnt[a,b][j]and int(v['N_per_cell'])==1536,'published K counts mismatch')
print('Exclusively fixed n16/m6/p10. 135168 saved words independently scored; all 88 exact counts match.')
