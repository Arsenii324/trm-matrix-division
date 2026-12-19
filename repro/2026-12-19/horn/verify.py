#!/usr/bin/env python3
"""Independently grade the two fixed definite-Horn panels."""
from pathlib import Path
import numpy as np,json
P=Path(__file__).resolve().parent
def closure(x):
 assert x.shape[1]==64
 a,b,c=(x[:,16:].astype('i2').reshape(len(x),16,3)-1).transpose(2,0,1)
 ix=np.broadcast_to(np.arange(len(x))[:,None],a.shape); s=x[:,:16]==18; result=[s.copy()]
 for _ in range(16):
  active=s[ix,a]&((b==-1)|s[ix,np.maximum(b,0)])
  q=s.copy();q[ix[active],c[active]]=True; result.append(q);s=q
 return np.asarray(result,dtype='u1')+17
with np.load(P/'returns.npz',allow_pickle=False)as f:
 assert f['base_x'].shape==(2816,64) and f['router_x'].shape==(1024,64)
 x=closure(f['base_x'])[-1];z=closure(f['router_x']);m=f['base_kind']==0; r={}
 for k in f.files:
  if k.startswith('b_'):
   v=(f[k]==x).all(1);r[k]=[int(v.sum()),int(v[m].sum()),int(v[~m].sum())]
  if k.startswith('r_'):
   v=f[k]==z; r[k]=[int(v[-1].all(1).sum()),int(v.all((0,2)).sum())]
assert r==json.loads((P/'expected.json').read_text())
print('PASS: independently checked definite-Horn closure and trajectories from the printed rules.')
