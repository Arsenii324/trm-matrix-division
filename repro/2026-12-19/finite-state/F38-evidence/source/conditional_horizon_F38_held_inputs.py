"""F38 held input-only fixture: same tape, moved local arithmetic windows."""
import argparse,fcntl,itertools,hashlib,json,os
from pathlib import Path
import numpy as np
from conditional_horizon_F38_inputs import D,W,fixtures,dig,independent,direct

OUT=D/'confirm-position-age'
PROTO=Path(__file__).with_name('conditional-horizon-F38-held-prelock.md')
PRE=PROTO.parents[2]/'research/finite-F38-dev-to-confirm-gate.md'
RNG=20261219094411
N=12
Q0=(19,31);Q1=(43,59)
ROLES=('base','early_KEEP_to_FLIP','late_KEEP_to_FLIP','strictly_after_both_order')
H=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
READ=lambda f:json.loads(f.read_bytes())

def gate():
 f=D/'dev-grades/phase-comparisons.json'
 assert H(f)=='7ffdf4b26bb9f9bc0009cee0a7b8e1a62954e6448955e0664a0b38e91560776b'
 assert H(PRE)=='09c598fa3bcdfb0529b11d59871d0a2258297987e43b2ec37e0873e7dafc60f1'
 r=READ(f)
 name='long_endpoint_K8 minus short_spread_K8'; out={}
 for s,t in itertools.product(('29','53'),('RESET','PARITY')):
    u=r['summary'][s]['32'][t]['long']['paired_same_geometries'][name]
    assert u['effect_pp'][0]>=5 and u['paired_program_bootstrap95_pp'][0][0]>0
    out[f'{s}:{t}']={'paired_full_gain_pp':u['effect_pp'][0],
      'paired_whole_family_ci95':[u['paired_program_bootstrap95_pp'][0][0],u['paired_program_bootstrap95_pp'][1][0]]}
 return {'phase_cmp_SHA':H(f),'prenamed_gate_SHA':H(PRE),'passed_fixed32_same_contrast':out}

def cells():
 for q0,q1 in itertools.product(Q0,Q1):
    for age in (2,4,6,10): yield 0,q0,q1,age,-1,-1
    for density,parity in itertools.product((0,1),(0,1)): yield 1,q0,q1,-1,density,parity

def make_one(r,j,k0):
 t,q0,q1,age,dense,expect=k0;w=r.choice(np.arange(5,7,dtype=np.int16),W-1,p=(.75,.25) if j%2==0 else(.45,.55))
 tail=r.choice(np.arange(q1,W-1),size=4,replace=False)
 prior=-1
 if t==0:
  p0=q0-age-1;p1=q1-age-1;assert 0<p0<q0<=p1<q1
  sem=r.choice(np.arange(5,7,dtype=np.int16),age);u=int(r.integers(0,age));sem[u]=5
  g=7+j%2;w[p0:q0]=[g,*sem];w[p1:q1]=[g,*sem]
  if (j//2)%2:
   prior=int(r.integers(p0));w[prior]=15-g
  u0=p0+1+u;u1=p1+1+u
 else:
  assert age==-1 and expect in (0,1) and dense in (0,1)
  gap=q1-q0;n0=2+expect if not dense else (gap//2)//2*2+expect
  assert n0>=2 and n0<=gap-2
  w[q0:q1]=5; w[r.choice(np.arange(q0,q1),size=n0,replace=False)]=6
  u0=int(r.integers(0,q0));w[u0]=5;u1=int(r.choice(np.flatnonzero(w[q0:q1]==5)))+q0
  assert (w[q0:q1]==6).sum()%2==expect
 w[tail]=[6,6,5,6];v=np.broadcast_to(w[None],(4,len(w))).copy()
 actions=[(u0,int(tail[0])),(u1,int(tail[1])),(int(tail[2]),int(tail[3]))]
 assert len({x for p in actions for x in p})==6 and v[0,u0]==v[0,u1]==5
 for j0,(a,b) in enumerate(actions,1):v[j0,[a,b]]=v[j0,[b,a]]
 assert np.array_equal(np.sort(v,axis=-1),np.broadcast_to(np.sort(w),(4,len(w))))
 return v,prior,actions

def verify(data):
 x,y,c,edit=(data[k] for k in ('x','y','cells','edit_indices'))
 n=len(x);assert x.shape==y.shape==(n,4,2,W) and c.shape==(n,7)
 assert np.array_equal(x[:,:,0,1:],x[:,:,1,1:]) and ((x[:,:,0,0]==3)&(x[:,:,1,0]==4)).all()
 assert len(set(data['literal_sha'].tolist()))==4*n
 assert (y[...,:1]==-100).all()
 for k,r in enumerate(c):
  t,q0,q1,age,dense,sign,prior=map(int,r)
  w=x[k,:,0,1:]; a=y[k]
  assert all(dig(z)==h0 for z,h0 in zip(w,data['literal_sha'].reshape(-1,4)[k],strict=True))
  assert np.array_equal(a,[[independent(z,b) for b in (0,1)] for z in w])
  assert np.array_equal(np.sort(w,axis=-1),np.broadcast_to(np.sort(w[0]),w.shape))
  for j,(u,v) in enumerate(edit[k],1):
   assert set(np.flatnonzero(w[j]!=w[0]))=={int(u),int(v)}
  assert ((a[1,:,q0]!=a[0,:,q0]).all() and (a[2,:,q1]!=a[0,:,q1]).all() and
       np.array_equal(a[2,:,:q0+1],a[0,:,:q0+1]) and np.array_equal(a[3,:,:q1+1],a[0,:,:q1+1]))
  assert (a[1,:,q1]!=a[0,:,q1]).all()==bool(t)
  if t==0:
   p0,p1=q0-age-1,q1-age-1
   assert np.array_equal(w[0,p0:q0],w[0,p1:q1]) and (w[0,p0]>=7) and (w[0,p1]>=7)
  else:
   n0=int((w[0,q0:q1]==6).sum());gap=q1-q0
   assert (w<7).all() and n0%2==sign and n0==(2+sign if not dense else (gap//2)//2*2+sign)
 return dict(total_program_families=n,all_complete_literal_tapes=4*n,physical_start_variants=8*n,
   reset=int((c[:,0]==0).sum()),parity=int((c[:,0]==1).sum()),independent_truth_both_queries_and_variants=True)

def build(seen):
 r=np.random.default_rng(RNG); xx=[];yy=[]; cc=[]; IDs=[];ed=[];reject=0
 for cell in cells():
  for j in range(N):
   for _ in range(2000):
    v,pr,m=make_one(r,j,cell);zz=[dig(z) for z in v]
    if len(set(zz))==4 and not (set(zz)&seen):break
    reject+=1
   else:raise ValueError('literal exclusion bound hit')
   seen.update(zz);IDs.extend(zz);cc.append((*cell,pr));ed.append(m)
   xx.append([[[3+b,*z] for b in (0,1)] for z in v]); yy.append([[direct(z,b) for b in (0,1)] for z in v])
 return dict(x=np.asarray(xx,np.int16),y=np.asarray(yy,np.int16),cells=np.asarray(cc,np.int16),
             literal_sha=np.asarray(IDs,dtype='U64'),edit_indices=np.asarray(ed,np.int16)),reject

def main(replay):
 assert PROTO.is_file(); g=gate(); OUT.mkdir(mode=0o700,parents=True,exist_ok=True)
 with (OUT/'inputs.lock').open('a') as lock:
  fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  p=OUT/'inputs.npz'; q=OUT/'input-only.json'; old,history=fixtures()
  for name in ('train','dev'):
   f=D/(name+'.npz')
   with np.load(f,allow_pickle=False) as t:keys=t['latent_words_sha'].tolist()
   old.update(keys);history[name]={'sha':H(f),'literal_sha_only_count':len(keys)}
  d,reject=build(old);proof=verify(d);assert proof['total_program_families']==384
  if replay:
   with np.load(p,allow_pickle=False) as v:assert set(v.files)==set(d) and all(np.array_equal(v[k],t) for k,t in d.items())
  else:
   assert not p.exists() and not q.exists()
   tmp=p.with_suffix('.partial')
   with tmp.open('xb') as f:np.savez_compressed(f,**d);f.flush();os.fsync(f.fileno())
   tmp.replace(p)
  doc=dict(protocol=H(PROTO),gate=g,exact_raw=H(p),proof=proof,source=H(Path(__file__)),existing_metadata_only=history,
           input_seed=RNG,source_roles=ROLES,width=W,rejected_literal_draws=reject,forecasts_run_by_input_generator=False)
  b=(json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
  if replay:assert q.read_bytes()==b
  else:
   with q.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
  print('F38 hold input only',H(q),H(p),proof,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');main(p.parse_args().check_only)
