"""Frozen bounded evaluator for F36; use only after physical Mac reconnect."""
import argparse,fcntl,itertools,os,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import conditional_width_transfer_grade as w
from conditional_prefix_convergence_fit import D as FIT,SEEDS,MARK,MODES
from conditional_objective_fresh_inputs import D as HOLD
from conditional_width_transfer_inputs import D as OLD
from conditional_observation_candidate import DYNAMIC
from separate_score import OUT,storage,T,need
D=FIT/'observation';W=65;epsilon=.025;CAPS=(4,8,16,32,64)

def actors():
 q=storage.read(FIT/'complete.json');a={}; info={}
 for s in SEEDS:
  d=FIT/f's{s}';k=d/'complete.json';r=storage.read(k); p=storage.read(d/'plan.json'); u=T.load(d/'resume.pt',map_location='cpu',weights_only=True);v=r['training_CPU']
  need(storage.sha(k)==q['results'][str(s)] and storage.sha(d/'plan.json')==u['plan']==r['plan'] and u['update']==640 and len(set(r['calls'].values()))==len(set(r['labels'].values()))==1,'same registered actual physical fit not complete')
  coarse=max(v.values())/min(v.values())-1 > epsilon; g={};m={}
  for arm in MODES:
   m[arm]=[640]
   if coarse:
    marks=[c['u'] for c in u['logs'][arm] if c['u'] in MARK and c['actual_cpu']<=min(v.values())]
    need(marks,'no interpretable near-time mark');m[arm]+= [max(marks)] if max(marks)!=640 else []
   g[arm]={}
   for n in m[arm]:
    p0=d/f'{arm}-{n}.pt';digest=storage.sha(p0); ck=T.load(p0,map_location='cpu',weights_only=True);need(r['actual_fits'][arm][str(n)]==digest and ck['plan']==r['plan'] and ck['step']==n,'wrong schema or previously registered actor drift')
    g[arm][str(n)]=dict(weights=digest, rel=str(p0.relative_to(OUT)),state_field='weights',fit_plan=r['plan'])
  a[str(s)]=g;info[str(s)]=dict(actual_cpu=v,near_equal_cpu=not coarse,exact_step640=True,study_marks=m)
 return a,info

def load(p):
 with np.load(p,allow_pickle=False) as t:return dict(t)

def grade(raw,x,y,c,caps,role):
 need(np.array_equal(raw['index'],np.arange(len(c))) and np.array_equal(raw['cells'],c),'candidate geometry/reference data not same')
 rows=np.arange(len(c)); q=c[:,1]; v=np.arange(W)[None,None,None,:]; graded=(v>0)&(v<=q[:,None,None,None]); target=y[rows,:,:,q]; finish={}; metric_names=('full','endpoint','pool_full','chosen_full','earliest_error_or_H+1','local_violation','wrong_but_consistent')
 op=x[...,1:]; need(((op>=5)&(op<=8)|(op==0)).all(),'out-of-scope finite alphabet')
 for cap in caps:
  levels=[t for t in caps if t<=cap];B=np.stack([raw[f'board_{a}'] for a in levels]);E=np.stack([raw[f'energy_{a}'] for a in levels]);need(np.isfinite(E).all(),'actual scalar all finite');b=B[-1];valid=((B==y[None])|~graded[None]).all(-1);which=E.argmin(0);got=np.take_along_axis(valid,which[None],axis=0)[0];
  local_previous=np.concatenate([x[...,0:1]-2,b[...,1:-1]],axis=-1); primary_value=b[...,1:]; local_expected=np.where(op==6,3-local_previous,np.where(op>=7,op-6,local_previous));
  site=graded[...,1:]; right=(primary_value==y[...,1:]);bad=(~right)&site;consistent=(primary_value==local_expected)&np.isin(local_previous,[1,2]);
  measures=np.stack((valid[-1],b[rows,:,:,q]==target,valid.any(0),got,np.where(bad.any(-1),bad.argmax(-1)+1,q[:,None,None]+1),
              ((~consistent)&site).sum(-1),(bad&consistent).sum(-1)),axis=-1)
  min_ties=(E==E.min(0)).sum(0)>1
  # Width retention guarantees exact earlier raw state invariance but detect selected-board differences separately.
  dyn4=raw[f'pre_literal_raw_max_{cap}']; need(not (dyn4>0).any(),'trained conditional route violated exact structural invariance')
  k0={};pts={}
  for k,key in enumerate(('RESET','PARITY')):
   for end in sorted(set(q)):
    j=(c[:,0]==k)&(q==end);n0=int(j.sum());need(n0>0,'empty entire query/task cohort');count=measures[j]
    k0[f'{key}:{end}']=dict(physical_groups=n0,metrics={n:count[...,i].sum().item() for i,n in enumerate(metric_names)},plots_suffix_count=count.shape[1]*count.shape[2]*n0,
      base_flip_any_endpoint=int((b[j,0,:,end]!=b[j,1,:,end]).sum()) if role=='fresh' else None,
      base_flip_both_lawful_endpoint=int(((b[rows,0,:,q]==target[:,0])&(b[rows,1,:,q]==target[:,1]))[j].sum()) if role=='fresh' else None,
      max_earlier_raw_delta=float(dyn4[j].max()),n_min_energy_ties=int(min_ties[j].sum()))
    if role=='fresh':
     for age,past in sorted(set(map(tuple,c[j][:,[2,5]]))):
      z=j&(c[:,2]==age)&(c[:,5]==past);pts[f'{key}:{end}:{age}:{past}']={k:int(measures[z,...,i].sum()) for i,k in enumerate(metric_names[:4])};
  finish[str(cap)]=dict(stats=k0,age_and_prior_reset=pts,vars=list(metric_names))
 return finish

def run(role,verified):
 need(verified and not (OUT/'PAUSE').exists(),'verified owner Mac reconnect not supplied/not ready');T.set_num_threads(1);actor,logs=actors(); guard=storage.guard(cpu=True);home=D/role;home.mkdir(mode=0o700,parents=True,exist_ok=True)
 if role=='fresh':
  v=storage.read(HOLD/'input-cold-proof.json');f=HOLD/'inputs.npz';c0=D/'exposed'/'independent-cold-proof.json';p0=D/'exposed'/'plan.json';z0=storage.read(c0) if c0.exists() else {};need(v['input_hash']==storage.sha(f) and z0.get('all_quick_score_board_choice_oracle_exact') and z0.get('plan')==storage.sha(p0),'independent input custody or older cold technical grade missing');caps=CAPS;domain=HOLD
 else:
  f=OLD/'inputs.npz';v=storage.read(OLD/'input-only.json');need(v['input_hash']==storage.sha(f),'older exposed fixture changed');caps=CAPS[:-1];domain=OLD
 s=load(f);x,y,c=(s[t] for t in ('x','y','cells'))
 if role=='exposed':
  picked=[]
  for k,q,a in sorted(set(map(tuple,c[:,:3]))):
   z=np.flatnonzero((c[:,:3]==[k,q,a]).all(1));need(len(z)>=2,'exposed width calibration not enough');picked.extend([z[0],z[-1]])
  x,y,c=(m[picked] for m in (x,y,c)); selection=list(map(int,picked))
 else: selection='all input-only original order'
 out=home/'complete.json'; lp=home/'plan.json'; pl=dict(actor=actor,origin=storage.sha(FIT/'complete.json'),evidence_program=storage.sha(Path(__file__)),protocol=storage.sha(Path(__file__).with_name('conditional-objective-eval-prelock.md')),data=storage.sha(f),cases=selection,training_timing=logs,physical_caps=list(caps),no_new_ranking_policy=True,independent_new_tapes=(role=='fresh'))
 with (home/'serial.lock').open('a') as lock:
  fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);need(not out.exists(),'already sealed previously; no rerun');
  if lp.exists():need(storage.read(lp)==pl,'checked evaluator or actor changed');
  else:storage.put(lp,pl)
  for s, arms in actor.items():
   kernel,_=w.getactor(int(s),arms[MODES[0]]['640'],W,None);core=kernel.model.inner
   with T.random.fork_rng(devices=[]):T.manual_seed(20261219080723+int(s));z=core.fresh_states((len(c),W,core.config.hidden_size),core.lm_head.weight)
   arm_receipt={}
   for arm,steps in arms.items():
    for mark,a in steps.items():
     dest=home/f'{s}-{arm}-{mark}.json';arr=dest.with_suffix('.npz');net,pe=w.getactor(int(s),a,W,None);physical=[];timer=[];level=net.model.inner.level
     if not dest.exists():
      def now(*args):timer.append(time.process_time())
      def finish(*args):physical.append(time.process_time()-timer.pop())
      h0=level.register_forward_pre_hook(now);h1=level.register_forward_hook(finish)
      try:
       with patch.object(w,'CAP',caps),patch.object(w,'D',home): raw,times=w.actual(net,x,c,z,DYNAMIC,W)
      finally:h0.remove();h1.remove()
      need(len(physical)==times['actual_update_count'] and not timer and len(physical)%max(caps)==0,'physical calls not tracked at same batch resolution')
      measure=np.asarray(physical).reshape(-1,max(caps));times['physical_level_process_CPU_by_iteration']={str(a):float(measure[:,:a].sum()) for a in caps}
      if arr.exists():
       v=load(arr);need(set(v)==set(raw) and all(np.array_equal(v[k],raw[k]) for k in v),'earlier interrupted inference was not exactly repeatable')
      else:storage.write_np(arr,raw)
      storage.put(dest,dict(plan=storage.sha(lp),weight=a['weights'],raw=storage.sha(arr),clock=times,score=grade(raw,x,y,c,caps,role)))
     r=storage.read(dest);need(r['plan']==storage.sha(lp) and r['weight']==a['weights'] and r['raw']==storage.sha(arr),'bad grade custody');arm_receipt[f'{arm}:{mark}']=storage.sha(dest);storage.guard(cpu=False)
   storage.put(home/f'seed-{s}.json',arm_receipt)
  storage.put(out,dict(plan=storage.sha(lp),data=storage.sha(f),verified_records={str(s):storage.sha(home/f'seed-{s}.json') for s in SEEDS},actual_work=True,needs_independent_cold_summary=True,guard=guard));print(storage.sha(out),out,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('exposed','fresh'));p.add_argument('--verified-after-Mac-reconnect',action='store_true');a=p.parse_args();run(a.stage,a.verified_after_Mac_reconnect)
