"""Qualified DEV only: a physically early-return model emits the same bits as the recorded prefix."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import release as z
import train as t
from bench_bank import check,put,read,sha,HSET
OUT=t.OUT
def main():
 torch.set_num_threads(1)
 d=read(OUT/'selection.json')
 check(d['registration']==sha(OUT/'data/registration.json'),'test selector custody')
 dev=t.role('dev'); q={}
 with patch.object(t.net,'unpack',t.unpack),patch.object(t.net.RawRows,'bind',t.bind):
  for a in t.MODELS:
   for actor in ('frozen','tuned'):
    w=d['fit_choices'][a];m,weights,profile,scale=z.load(a,11,actor=='tuned',w)
    for h in HSET:
     x={k:v[:8]for k,v in dev[h].items()if k in ('A','b','known')}
     largest=128
     select=w['exit_caps'][str(h)]
     target_clock=d['time_comparison_book']['batch8_common_budget'][str(h)]['64']['measured_cap_per_actor'][f'{actor}-{a}']
     caps=tuple(sorted({64,128,select}|({target_clock}if target_clock else set())))
     l,b=t.trace(m,a,x,11,h,profile,scale,caps)
     outs={}
     for n,k in enumerate(caps):
      if k==largest:continue
      direct,receipt=t.trace(m,a,x,11,h,profile,scale,(k,),only_one=True)
      check(np.array_equal(direct[:,:,0],l[:,:,n]) and b['starts']==receipt['starts'] and receipt['actual_module_calls']==2*k,
           'actual direct timing cap changed output compared with logged prefix')
      outs[str(k)]=receipt
     q[f'{actor}-{a}-H{h}']=dict(cover=caps,verified_outputs=outs,weights=weights)
 dest=OUT/'clock-prefix-gate.json'
 put(dest,dict(selection=sha(OUT/'selection.json'),source=sha(Path(__file__)),same_data_and_rng=True,
  development_only=True,each_known_bit_is_given_and_identical=True,all_verified_rows=q))
 print('direct physically shorter vs logged long trajectory outcome and RNG identical on dev',len(q),sha(dest),flush=True)
if __name__=='__main__':main()
