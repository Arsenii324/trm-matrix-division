#!/usr/bin/env python3
"""Independent return-only regrade for the fixed 576 clean 16-bit instances."""
from pathlib import Path
import numpy as np,sys,json,hashlib
W=Path(sys.argv[1]).resolve();Q=Path(sys.argv[2]).resolve()
H=W/'sapfir-colab-verification-20261218';U=H/'confidence-order-xor16/conditioning'
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rd=lambda p:json.loads(Path(p).read_bytes())
lock=rd(Q/'LOCK-NATIVE.json');assert lock['plan']==h(Q/'PLAN.md') and lock['eval']==h(Q/'r64.py')
data=Q/'input.npz'
if not data.exists():data=W/lock['input']
assert h(data)==lock['input_sha'];D=dict(np.load(data,allow_pickle=False));n=len(D['ids']);assert n==576
A,b,known,cell=[D[k]for k in ('A','b','known','cell')]
arms=[rd(U/'data-lock.json')['cells'][i] if (U/'data-lock.json').is_file() else ['fan1','fan3','fan6','pair2','pair4','rnd8','rnd14','rnd20','fan2','fan4','rnd11','rnd17'][i]for i in range(12)]
assert arms==['fan1','fan3','fan6','pair2','pair4','rnd8','rnd14','rnd20','fan2','fan4','rnd11','rnd17']
lookup=set(range(2));I=np.arange(n);use=b>=0;WIS=1<<np.arange(16)
assert set(A.flat)<=lookup and set(b.flat)<= {-1,0,1} and set(known.flat)<= {-1,0,1}
assert len(set(D['ids']))==n and np.array_equal(A.sum(-1)==3,use)
T=tuple(tuple((tuple(np.flatnonzero(row)),int(s))for row,s in zip(mm,v)if s>=0)for mm,v in zip(A,b))
knownM=((known>=0)@WIS);knownV=((known==1)@WIS)
def truth(z):
 assert z.ndim==3 and z.shape[1:]==(576,16)and set(z.flat)<=lookup
 out=np.empty(z.shape[:2],dtype=bool)
 for r,y in enumerate(z):
  k=y@WIS
  for i,t in enumerate(T):
   w=int(k[i]);out[r,i]=(w&int(knownM[i]))==knownV[i] and all(((w>>i0)^(w>>j)^(w>>k0))&1==s for (i0,j,k0),s in t)
 return out
pick=lambda k,p:np.where(known>=0,known,k)
detect=lambda mask:int(np.count_nonzero(mask))
summary={}
for tag,s in sorted(lock['models'].items()):
 p=Q/('return-'+tag+'.npz');jp=p.with_suffix('.json')
 if not p.is_file()or not jp.is_file():continue
 rec=rd(jp);assert h(p)==rec['raw'] and rec['weight']==s['weights'] and rec['lock']==h(Q/'LOCK-NATIVE.json') and rec['first_4_exact_all_ids_prob_words']
 d=dict(np.load(p,allow_pickle=False));assert tuple(d['depth'])==(4,8,16,32,64) and np.array_equal(d['ids'],D['ids'])
 a=d['raw'];raw=truth(a);out=truth(pick(a,known))
 alt=None
 r=tag.split('-')[0]
 if r=='ebr':
  alt=truth(pick(d['alt16'],known))
  ix=d['alt16_E_RMS'].argmin(0);iy=d['alt16_E_raw'].argmin(0)
  assert np.array_equal(alt[0],out[2])
  assert rec['actual']==n*(64+3*16)and rec['live_initializations']==4*n and rec['alternate_source_calls_per_chain']==16 and rec['alternate_independent_starts']==4
 else:assert rec['actual']==n*64 and rec['live_initializations']==n
 assert d['relative_moves_unnormalized'].shape==(5,n)
 t={}
 for name,v in [('all',np.ones(n,bool)),('given10',(known>=0).sum(1)==10),('unpin',(known>=0).sum(1)==0)]+[(s,cell==j)for j,s in enumerate(arms)]:
  ck=out[:,v];rw=raw[:,v];cc=(ck[-1]|ck[0]); both=ck[-1]&ck[0];chg=ck[0]^ck[-1]
  cs=np.asarray(ck.sum(1),int).tolist();rs=np.asarray(rw.sum(1),int).tolist();
  bg=detect(ck.any(0));mask0=ck[0];mask64=ck[-1]
  z={'n':detect(v),'one_copy_given':cs,'one_raw_output':rs,'both_hit_4_and_64':detect(both),'worse_vs_4':detect(chg&mask0),'better_vs_4':detect(chg&mask64),
     'path_coverage_available_at_any_of_5_not_a_policy':bg,'path_coverage_only_not_last':bg-int(cs[-1]),
     'actual_state_changed_at_64':detect(d['relative_moves_unnormalized'][-1,v]>0)}
  if alt is not None:
   a4=alt[:,v];cc=a4.any(0);sel=alt[ix,I][v];selraw=alt[iy,I][v]
   z.update(four_at_16_first=detect(a4[0]),four_at_16_selected=detect(sel),four_at_16_any=detect(cc),four_at_16_selected_raw_energy=detect(selraw),
      four_at_16_selected_diff_cases=detect(sel^mask64),four_at_16_energy_has_exposed_solution_not_chosen=detect(cc&~sel))
  t[name]=z
 summary[tag]={'raw':rec['raw'],'weights':rec['weight'],'cpu_evaluation_instrumented':rec['cpu_seconds'],'actual_full_calls':rec['actual'],'first4_equal':True,'exact_init_count':rec['live_initializations'],'groups':t}
 print(tag,[(k,z['one_copy_given'],z.get('four_at_16_selected'),z.get('four_at_16_any'),z['path_coverage_available_at_any_of_5_not_a_policy']) for k,z in t.items()if k in ('all','given10','unpin')],flush=True)
assert len(summary)==12
dest=Path(sys.argv[3])if len(sys.argv)>3 else Q/'SCORES-NATIVE.json'
v=json.dumps({'n_complete':12,'one_chain_depth':[4,8,16,32,64],'test_input':lock['input_sha'],'native_trigger':h(Q/'LOCK-NATIVE.json'),'grade_protocol':'Boolean witness validity and original known-bit restore in 16-bit clean case; fixed snapshot; no model, truth-based selector, execution or new training','details':summary},sort_keys=True,indent=2)+'\n'
if dest.exists():assert dest.read_text()==v
else:dest.write_text(v)
print('PRIMARY INDEPENDENT',h(dest),flush=True)
