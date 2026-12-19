#!/usr/bin/env python3
"""Grade saved answers on fixed synthetic 5-variable, 10-clause two-literal cases."""
from pathlib import Path
import numpy as np,json
P=Path(__file__).resolve().parent
with np.load(P/'returns.npz',allow_pickle=False)as f:
 x=f['x']; xgrp=f['group'];assert x.shape==(304,10,2) and (x<10).all() and ((x[:,:,0]%5)!=(x[:,:,1]%5)).all()
 def sat(w):return ((((w[:,:,None,None]>>(x%5)[:,None])&1)^(x//5)[:,None]).any(-1)).all(-1)
 truth=sat(np.broadcast_to(np.arange(32,dtype='u4'),(len(x),32))).any(1); r={}
 for nm in sorted(k[:-5] for k in f.files if k.endswith('_word')):
  words=f[nm+'_word'];assert words.shape==(304,4) and (words<32).all()
  w=sat(words);sel=f[nm+'_selected']; assert np.array_equal(sel,f[nm+'_energy'].argmin(1))
  yes=f[nm+'_class_sat']; ret=w[np.arange(len(w)),sel];r[nm]={}
  for g in range(3):
   m=xgrp==g; r[nm][str(g)]=[int(m.sum()),int(truth[m].sum()),int(w[m,0].sum()),int(w[m].any(1).sum()),int(ret[m].sum()),int((yes[m]==truth[m]).sum())]
assert r==json.loads((P/'expected.json').read_text())
print('PASS: finite binary two-literal input, emitted witness, and classification counts for 36 saved arms.')
