"""Independent observed result computation by physical geometry, only from solved diagnostic raw NPZ."""
from pathlib import Path
import argparse, itertools
import numpy as np
from conditional_objective_eval import D,load,storage,need,OLD,HOLD
from conditional_prefix_convergence_fit import SEEDS, MODES

def ensemble(pred,truth,energy,caps,q):
 C=[]
 for cap0 in range(len(caps)):
  hit=[]
  for var,b in itertools.product(range(4),range(2)):
   one=pred[:cap0+1,var,b,1:q+1]; Y=truth[var,b,1:q+1];ok=[bool(np.array_equal(Y,p)) for p in one]; low=min(range(len(ok)),key=lambda t:(energy[t,var,b],t));
   x=one[-1];z=[j+1 for j,(a,b0) in enumerate(zip(x,Y,strict=True)) if a!=b0]; first=min(z,default=q+1);
   hit.append([ok[-1],x[-1]==Y[-1],any(ok),ok[low],first]);
  C.append(hit)
 return np.asarray(C)

def check(role):
 home=D/role;j=home/'complete.json';p=home/'plan.json';k=storage.read(j);m=storage.read(p);d=HOLD if role=='fresh' else OLD;f=d/'inputs.npz';out=home/'independent-cold-proof.json';need(k['plan']==storage.sha(p) and m['data']==k['data']==storage.sha(f) and not out.exists(),'already sealed or evaluation/prelock raw state changed'); a=load(f); yy,c=(a[k] for k in ('y','cells'))
 if role=='exposed': yy,c=(z[m['cases']] for z in (yy,c))
 caps=m['physical_caps']; calls={};cnt={}; marg={}; delta={}
 for s in SEEDS:
  rec=home/f'seed-{s}.json';items=storage.read(rec);need(k['verified_records'][str(s)]==storage.sha(rec),'wrong actor set');A={}
  for index,identity in items.items():
   arm,mark=index.split(':');fr=home/f'{s}-{arm}-{mark}.json';raw=fr.with_suffix('.npz');r=storage.read(fr);need(r['raw']==storage.sha(raw) and storage.sha(fr)==identity and r['plan']==k['plan'],'cannot independently grade moved bytes');q=load(raw);
   p0=np.stack([q[f'board_{a}'] for a in caps]); e=np.stack([q[f'energy_{a}'] for a in caps]);
   need(np.array_equal(q['cells'],c) and np.array_equal(q['index'],np.arange(len(c))) and np.isfinite(e).all(),'case order/score finite support changed');
   a0=np.asarray([ensemble(p0[:,i], yy[i],e[:,i],caps,int(q0)) for i,q0 in enumerate(c[:,1])]);
   var={}
   for pos,a in enumerate(caps):
    groups={};
    for t,name in enumerate(('RESET','PARITY')):
     for length in sorted(set(c[:,1])):
      z=(c[:,0]==t)&(c[:,1]==length);table=a0[z,pos];total=len(table);k0=f'{name}:{length}'; n0=tuple(int(table[...,i].sum()) for i in range(4));
      need(n0==tuple(r['score'][str(a)]['stats'][k0]['metrics'][metric] for metric in ('full','endpoint','pool_full','chosen_full')),'cold exact board, endpoint, choice, or oracle differs');
      ncorrect=(table[...,0]>0).any(1);groups[k0]=dict(total_groups=total,metrics=list(n0),median_first_error_or_no_error_q_plus_one=float(np.median(table[...,4])),
          family_any_last_correct=int(ncorrect.sum()),one_sided_95_upper_family_incidence_if_zero=(float(1-.05**(1/total)) if not ncorrect.any() else None));
    var[str(a)]=groups
   A[arm,int(mark)]=a0;cnt[f'{s}/{index}']=var;calls[f'{s}/{index}']=r['clock']['actual_update_count'];
  C={};
  for arm in MODES[1:]:
   lhs=A[arm,640];rhs=A[MODES[0],640];pos={}
   for (task,query) in sorted(set(map(tuple,c[:,:2]))):
    p0=(c[:,0]==task)&(c[:,1]==query); n=int(p0.sum());d0=(lhs[p0,...,:4]-rhs[p0,...,:4]).sum(axis=2);p1=np.random.default_rng(s*20261219+int(query)*17+int(task)).integers(n,size=(4096,n));v=d0[p1].sum(axis=1)/(8*n)*100.;k0=f'{int(task)}:{int(query)}'
    pos[k0]={'same_group_pp':(d0.sum(axis=0)/(8*n)*100.).tolist(),'stratified_family_bootstrap_95':np.quantile(v,[.025,.975],axis=0).tolist()}
   C[arm]=pos
  delta[str(s)]=C
 storage.put(out,dict(plan=k['plan'],all_quick_score_board_choice_oracle_exact=True,all_same_actor_literal_schedule=storage.sha(f),actual_var_counts=cnt,model_comparisons_seed_paired_geom_replicates=delta,
    actual_step_calls=calls,physical_caps=caps,metrics=['full','query','oracle','chosen']));print(storage.sha(out),out,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('exposed','fresh'));a=p.parse_args();check(a.stage)
