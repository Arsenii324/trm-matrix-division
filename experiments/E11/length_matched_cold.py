"""Independent finite integer grading of same-input interventions; no Torch/model imports."""
from pathlib import Path
import numpy as np
import hashlib,json,os
ROOT=Path(__file__).resolve().parents[2]; D=ROOT/'artifacts/E11/length-matched'; R=D/'observations'
SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
READ=lambda p:json.loads(p.read_bytes())
S=(11,29,53); NAMES=('strm','attention','pairs')
PHYSICAL=(2,3,4,5,6,8,16,32,64)
POW=(1<<np.arange(16,dtype=np.uint32))
BAN='69e24d97702a96465e59d45e21785b044b0770348df987db1ea09f6c7d430d87'

def parity(w):
    a=w.copy()
    for t in (8,4,2,1): a ^= a>>t
    return (a&1).astype(np.int8)

def ci(z):
    # For single target [fixed seed, geometry]; contrasts are paired from same geometry.
    avg=z.mean(0)
    rng=np.random.default_rng(20261219100238)
    pick=rng.integers(len(avg),size=(4096,len(avg)))
    return (100*np.quantile(avg[pick].mean(1),[.025,.975])).tolist()

def main():
 plan=READ(R/'plan.json'); done=READ(R/'complete.json'); imm=READ(D/'input-only.json')
 assert SHA(R/'plan.json')==done['plan'] and SHA(D/'bank.npz')==plan['bank']==imm['bank_sha']==done['fixed_bank']==BAN
 assert SHA(D/'input-only.json')==plan['input_receipt']
 assert tuple(plan['seeds'])==S and tuple(plan['actors'])==NAMES and done['no_fit']
 assert all(SHA(ROOT/p)==h for p,h in plan['source'].items())
 assert SHA(ROOT/'artifacts/E11/extension64/independent-cold-proof.json')==plan['previous_exact_R64']
 with np.load(D/'bank.npz',allow_pickle=False) as t:
  A,b,k,truth,order,roots,groups,lengths,unused,ids=(t[h] for h in ('A','b','known','truth','order','roots','group','lengths','unused_known','ids'))
 caps=plan['actual_caps']; lookup=[caps.index(v) for v in PHYSICAL]
 assert A.shape==(384,20,16) and b.shape==(384,3,20) and k.shape==truth.shape==(384,3,16)
 assert np.array_equal(np.bincount(groups),[96]*4) and len(np.unique(ids))==1152
 assert (A[:,:6].sum(-1)==3).all() and (A[:,6:]==0).all() and (b[:,:,6:]==-1).all()
 base_known=(k[:,0]>=0)
 mw=A[:,:6].astype(np.uint32)@POW
 w=truth.astype(np.uint32)@POW
 assert (parity(w[:,:,None]&mw[:,None])==b[:,:,:6]).all() and ((k<0)|(k==truth)).all()
 # Exhaust the small finite witness set independently: numerically tests truth, signs, known bits and uniqueness.
 unique=np.empty_like(truth)
 for i in range(len(A)):
  free=np.flatnonzero(~base_known[i])
  assert len(free)==6 and int((order[i]>=0).sum())==6
  cand=((np.arange(64)[:,None]>>np.arange(6))&1).astype(np.uint32)@POW[free]
  for j in (0,1,2):
   full=cand+np.uint32(k[i,j,base_known[i]])@POW[base_known[i]]
   ok=(parity(full[:,None]&mw[i])==b[i,j,:6]).all(-1)
   assert ok.sum()==1
   unique[i,j]=((full[ok][0]&POW)>0).astype(np.int8)
   # Negative control: flip a free coordinate in the verified solution.
   wrong=full[ok][0]^POW[free[0]]
   assert (parity(wrong&mw[i])!=b[i,j,:6]).any()
  for q in (0,1):
   n=int(lengths[i,q])
   if n:
    want=np.zeros(16,dtype=bool); want[order[i,q,:n]]=True
    assert np.array_equal(truth[i,0]!=truth[i,q+1],want)
    rhs_changed=np.flatnonzero(b[i,0]!=b[i,q+1])
    assert np.array_equal(rhs_changed,[roots[i,q]]) and np.array_equal(k[i,0],k[i,q+1])
   else:
    assert q==1 and groups[i]==3 and b[i,0].tolist()==b[i,2].tolist() and base_known[i,unused[i]]
    assert np.array_equal(np.flatnonzero(k[i,0]!=k[i,2]),[unused[i]])
    assert np.array_equal(np.flatnonzero(truth[i,0]!=truth[i,2]),[unused[i]])
 assert np.array_equal(truth,unique)
 out={}; n_grade=0
 for name in NAMES:
  arrs=[]; margins=[]; lgl=[]; times={}
  for s in S:
   key=f'{name}-{s}'; rf=R/f'{key}.npz'; rec=rf.with_suffix('.json'); t=READ(rec)
   assert SHA(rec)==done['all_native_seed_actor_receipts'][key] and SHA(rf)==t['raw']
   assert t['bank']==BAN and t['plan']==done['plan'] and t['weights']==plan['weights'][key] and t['actual_max_horizon']==64
   assert t['ordinary_single_R8_all_views_exact'] and all(v['actual_module_calls']==384 for v in t['three_views'])
   assert all(v['native_starts']==t['three_views'][0]['native_starts'] for v in t['three_views'])
   with np.load(rf,allow_pickle=False) as f:m=f['margin']; assert np.array_equal(f['ids'],ids)
   assert m.shape==(384,3,len(caps),16) and np.isfinite(m).all()
   a=np.where(k[:,:,None]<0,m>0,k[:,:,None]).astype(np.uint32)
   word=a@POW
   valid=(parity(word[:,:,:,None]&mw[:,None,None,:])==b[:,:,None,:6]).all(-1)
   assert np.array_equal(valid,(a==truth[:,:,None,:]).all(-1))
   n_grade+=int(valid.size)
   arrs.append(a); margins.append(m); lgl.append(valid)
   times[str(s)]=dict(physical_module_calls=1152,cpu_seconds=sum(v['cpu'] for v in t['three_views']),
                     concurrent_wall_seconds=sum(v['wall'] for v in t['three_views']),pid=t['pid'],alpha=t['step_size'])
  a,m,lg=np.stack(arrs),np.stack(margins),np.stack(lgl)
  arm={}
  for g,(l1,l2) in enumerate(((1,5),(2,4),(3,3),(6,0))):
   ii=np.flatnonzero(groups==g); both=[]; data={}
   for q,L in enumerate((l1,l2)):
    if not L:continue
    tgt=order[ii,q,:L]; view=q+1
    tmp=a[:,ii,:,:,:]
    one=np.take_along_axis(tmp[:,:,0],tgt[None,:,None,:],axis=-1)
    two=np.take_along_axis(tmp[:,:,view],tgt[None,:,None,:],axis=-1)
    g0=np.take_along_axis(truth[ii,0],tgt,axis=-1);g1=np.take_along_axis(truth[ii,view],tgt,axis=-1)
    good=(one==g0[None,:,None,:])&(two==g1[None,:,None,:])
    flip=one!=two
    L_other=(l1,l2)[1-q]; untouched_good=None;unchanged=None;abs_other=None
    if L_other:
     o=order[ii,1-q,:L_other]
     ao=np.take_along_axis(tmp[:,:,0],o[None,:,None,:],axis=-1)
     bo=np.take_along_axis(tmp[:,:,view],o[None,:,None,:],axis=-1)
     extra=np.take_along_axis(truth[ii,0],o,axis=-1)
     untouched_good=((ao==extra[None,:,None,:])&(bo==extra[None,:,None,:])).all(-1)
     unchanged=(ao==bo).all(-1)
     mm0=np.take_along_axis(m[:,ii,0],o[None,:,None,:],axis=-1)
     mm1=np.take_along_axis(m[:,ii,view],o[None,:,None,:],axis=-1)
     abs_other=np.abs(mm0-mm1).max(-1)
    both.append(good[...,-1])
    full=lg[:,ii,0]&lg[:,ii,view]; s32=caps.index(32)
    series={}
    for pos,cap in zip(lookup,PHYSICAL,strict=True):
     far=good[:,:,pos,-1]
     series[str(cap)]=dict(
       geometry_groups=len(ii),endpoint_both_correct_per_seed=far.sum(1).tolist(),
       endpoint_both_correct_pct=float(far.mean()*100),conditional_geometry_paired_CI95=ci(far),
       every_target_position_both_correct_per_seed=good[:,:,pos].sum(1).tolist(),
       all_expected_target_flips=int(flip[:,:,pos].all(-1).sum()),
       target_all_both_correct_per_seed=good[:,:,pos].all(-1).sum(1).tolist(),
       other_component_any_decision_flip=(int((~unchanged[:,:,pos]).sum()) if unchanged is not None else None),
       other_component_both_correct_per_seed=(untouched_good[:,:,pos].sum(1).tolist() if untouched_good is not None else None),
       other_component_max_abs_raw_margin_delta=(float(abs_other[:,:,pos].max()) if abs_other is not None else None),
       both_whole_witness_per_seed=full[:,:,pos].sum(1).tolist(),
       endpoint_lost_vs_R32=int((good[:,:,s32,-1]&~far).sum()),
       endpoint_gained_vs_R32=int((~good[:,:,s32,-1]&far).sum()))
    data[f'target-{q}-H{L}']=series
   if len(both)==2:
    data['left-minus-right-endpoint_same_geometry']={}
    for pos,cap in zip(lookup,PHYSICAL,strict=True):
     delta=both[0][:,:,pos].astype(np.int8)-both[1][:,:,pos]
     data['left-minus-right-endpoint_same_geometry'][str(cap)]=dict(diff_pp=float(delta.mean()*100),
       conditional_geometry_paired_CI95=ci(delta),left_only_unmerged_per_seed=(delta>0).sum(1).tolist(),
       right_only_unmerged_per_seed=(delta<0).sum(1).tolist(),
       their_mean_endpoint_pct=float((both[0][:,:,pos].mean()+both[1][:,:,pos].mean())*50),
       both_paths_endpoints_correct_per_seed=(both[0][:,:,pos]&both[1][:,:,pos]).sum(1).tolist())
   else:
    free=~base_known[ii]
    changes=(a[:,ii,0]!=a[:,ii,2])&free[None,:,None,:]
    pin=np.take_along_axis(a[:,ii,0]!=a[:,ii,2],unused[ii][None,:,None,None],axis=-1)[...,0]
    assert pin.all()
    data['unused-known-bit-control_no_free_truth_change']={str(cap):dict(
      actual_base_and_control_legal_per_seed=(lg[:,ii,0,pos]&lg[:,ii,2,pos]).sum(1).tolist(),
      named_free_board_changed_per_seed=changes[:,:,pos].any(-1).sum(1).tolist(),
      matched_pin_copy_is_not_causal_credit=True)
      for pos,cap in zip(lookup,PHYSICAL,strict=True)}
   arm[f'H{l1}+{l2}']=data
  out[name]=dict(metrics=arm,physical_measured_three_view_timing=times)
 result=dict(bank=BAN,source=SHA(R/'complete.json'),cold_code=SHA(Path(__file__)),actual_horizons=PHYSICAL,
   seeds=list(S),independently_exhausted_unique_input_witnesses=1152,one_bit_wrong_control_rejected=1152,
   native_output_witnesses_independently_regraded=n_grade,
   same_geometry_is_bootstrap_unit_seeds_fixed_not_independent_for_population_CI=True,
   results_are_frozen_E11_mode_not_original_paper_checkpoint_performance=True,
   one_continued_trajectory_not_equal_compute_or_search_budget=True,results=out)
 p=R/'independent-cold-proof.json'
 with p.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 print('independently sealed',SHA(p),p.stat().st_size,'native outputs',n_grade)
 for method,rs in out.items():
  for g,ar in rs['metrics'].items():
   line=[(t,[mets[str(i)]['endpoint_both_correct_per_seed'] for i in (3,4,6,8,16,32,64)])
         for t,mets in ar.items() if t.startswith('target')]
   print(method,g,line)
if __name__=='__main__':main()
