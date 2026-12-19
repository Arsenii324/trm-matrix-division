#!/usr/bin/env python3
"""Read only portable frozen boards; verify exact independent F36 score counts."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import hashlib,json,sys
import numpy as np

def go(path):
 with ZipFile(path) as z:
  m=json.loads(z.read('MANIFEST.sha256.json'))
  assert z.testzip() is None
  assert len(z.namelist())==1+len(m) and all(hashlib.sha256(z.read(p)).hexdigest()==v for p,v in m.items())
  census={}
  for role in ('exposed','fresh'):
   f=f'proof/{role}'
   c=json.loads(z.read(f+'/independent-cold-proof.json')); d=json.loads(z.read(f+'/plan.json'))
   with np.load(BytesIO(z.read(f'reference/{role}-inputs.npz')),allow_pickle=False) as t:y,cells=(t[k] for k in ('y','cells'))
   if role=='exposed':y,cells=y[d['cases']],cells[d['cases']]
   count=0
   for k,v in c['actual_var_counts'].items():
    s,rest=k.split('/');mode,step=rest.split(':')
    with np.load(BytesIO(z.read(f'boards/{role}/{s}-{mode}-{step}.npz')),allow_pickle=False) as raw:
     caps=c['physical_caps']; assert np.array_equal(raw['cells'],cells) and np.array_equal(raw['index'],np.arange(len(cells)))
     boards=np.stack([raw[f'board_{a}'] for a in caps]); e=np.stack([raw[f'energy_{a}'] for a in caps])
     assert np.isfinite(e).all()
     assert all(not raw[f'pre_literal_raw_max_{a}'].any() for a in caps)
     pos=np.arange(len(cells)); at=cells[:,1]
     yy=((boards==y)|~((np.arange(y.shape[-1])[None,:]<=at[:,None])&(np.arange(y.shape[-1])[None,:]>0))[:,None,None]).all(-1)
     for j,a in enumerate(caps):
      pred=boards[j,pos,:,:,at]; gold=y[pos,:,:,at]
      pick=e[:j+1].argmin(0)
      values=[yy[j], pred==gold, yy[:j+1].any(0), np.take_along_axis(yy[:j+1],pick[None],axis=0)[0]]
      for key,cell in v[str(a)].items():
       task,query=key.split(':'); rows=(cells[:,0]==int(task=='PARITY'))&(at==int(query))
       assert int(rows.sum())==cell['total_groups'] and [int(x[rows].sum()) for x in values]==cell['metrics']
       count+=1
   census[role]=dict(all_frozen_counts_match=count,raw_actors=len(c['actual_var_counts']))
  print(json.dumps(census,sort_keys=True))
if __name__=='__main__':go(Path(sys.argv[1]))
