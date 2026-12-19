"""Pure paired literal DEV regrade and comparison; no inference/fit. One fixed seed53 block plus original s29."""
import ast,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import fit_s53 as f
A,D=f.A,f.DATA
V=('none','one-third','two-thirds')
K=(32,64,128)
M={12:(18,21,24),24:(36,42,48)}
C=('n12-long','n12-short','n24-long','n24-short')
P0=Path('/dev/shm/r25-s29-n12short-640-1280-owned/factorial-n12-dev/portable/raw/strm')
P1=Path('/dev/shm/r25-s29-n24short-640-1280-owned/strm/dev/strm-n24-short-s29-lr1.0-anchored-g8--stage-1280--N48--alpha0')
P2=Path('/dev/shm/r25-s29-train-dev-observe.JbB3hq/evidence/metric-observers/strm-n24-long-s29-lr1.0-anchored-g8/i1280/dev-fixed-48')
P3=f.OLD.parents[1]/'dev'/'strm-n24-long-s53-lr1.0-anchored-g8--stage-1280--N48--alpha0'
REF={
 (29,'n12-long'):(P0/'long','1e7f58acc52374f8a1098dcc26a8b71bd087f673e7e1f942def3424afdfcc805','4487ac7993ffcfe47d5447a938b6f36b7a58167b493c941aa6b103deecf34ae1'),
 (29,'n12-short'):(P0/'short','18e5292073448a0cc30e5e142526440e8df9877db56472a501530ed8f492759b','fc361c56925136af3fc7ddf175867350bb4b466ce373fd570896cf5e5103fb89'),
 (29,'n24-short'):(P1,'5afd0776c7a11c4527e59893e63b5dd32a52d387901698cc897a64bb48f5bcef','23b6a065d62e6c305ba7adbf380a7c56bf9f7c4fbbf7ad1e60e31a84c3aaf7fc'),
 (29,'n24-long'):(P2,'fa9b27e1b94574521e7eac3c7c7806cc005a9a546e11b5224ae0a81aeaa9f87f','14a79173c76b4dc8168e5285675e82227cb242f20e1d3c76af384f38bf619419'),
 (53,'n24-long'):(P3,'073c81cc9bb28b3c36bb61d3b93a606499b2804ac312e58e90233b9f8dfc75ad','42776775c0befaac62b97322a6b3ff8abe25bdd779b819ca22d932954ec551db')}
COLD='{cell}/out/metric-observers/{tag}/i1280/COLD-RECEIPT.json'
def pref(n,m):
 r=f.get(D/'registration.json');leaf=r['roles']['dev'][f'n{n}-m{m}'];d=D/leaf['filename']
 f.check(d.name==f'dev-n{n}-m{m}.npz'and f.h(d)==leaf['sha'],'inexact fixed DEV authorized source')
 with np.load(d,allow_pickle=False)as q:
  idx=sorted(range(len(q['ids'])),key=lambda i:hashlib.sha256(f'R25-DEV-first-v1:{m}:'.encode()+bytes(q['ids'][i])).digest())[:48]
  a={k:q[k][idx]for k in ('A','b','known','truth','ids')}
 return a
def read_ref(seed,cell):
 if (seed,cell)in REF:
  p,jh,rh=REF[seed,cell]; proof=None
 else:
  j=A/COLD.format(cell=cell,tag=f.tag(cell)); proof=f.get(j)
  p=Path(proof['roles']['dev']['cell_file'])
  p=p.with_suffix('')
  jh=proof['roles']['dev']['role_grade_sha'];rh=proof['roles']['dev']['role_raw_sha']
 j=Path(str(p)+'.json');r=Path(str(p)+'.npz')
 f.check(f.h(j)==jh and f.h(r)==rh,'reference locked raw or grade evidence mismatched')
 w=f.get(j)
 mf=w['manifest']if 'manifest'in w else w
 f.check(mf.get('actor',mf.get('method'))=='strm'and mf['seed']==seed and w.get('opt_steps',w.get('train_dose'))==1280 and w['alpha']==0 and
   w['raw_sha']==rh and w.get('held_opened') is not True,'wrong already-sealed native α0 role/age/seed')
 caps=tuple(w.get('caps',w.get('K')))
 indices=[caps.index(k)for k in K]
 with np.load(r,allow_pickle=False)as ff:u={b:ff[b]for b in ff.files}
 n=int(cell[1:3])
 f.check(mf['n']==n,'wrong target size')
 case_all={}; full_by_k=np.zeros(3,np.int64); strata={};by_view={v:[0,0,0]for v in V}
 for m in M[n]:
  x=pref(n,m); by=[]
  for j0,label in enumerate(V):
   if 'caps'in u:
    pfx=f'm{m}-{label}'
    bits=u[pfx+'-boards']; ids=u[pfx+'-ids']; cc=tuple(u['caps'].tolist()); metr=w['cells'][pfx]
   else:
    pfx=f'm{m}--{label}'
    bits=np.unpackbits(u[pfx+'-packed_boards'],axis=-1,bitorder='little',count=81)
    ids=u[f'm{m}--ids'];cc=tuple(u[f'm{m}--caps'].tolist());metr=w['cells'][str(m)][label]
   f.check(cc==caps and np.array_equal(ids,x['ids'])and bits.shape==(48,len(caps),81)and bits.dtype==np.uint8,
        'not same actual 48 ordered DEV named case IDs and single physical cut trajectory')
   p=x['known'][:,j0]
   f.check(((p[:,None]<0)|(bits==p[:,None])).all()and np.isin(bits,[0,1]).all(),'illegal word/pin copy in saved output')
   clause=((np.einsum('qmn,qkn->qkm',x['A'].astype(np.int16),bits.astype(np.int16))&1)==x['b'][:,None])
   whole=clause.all(-1); truth=(bits==x['truth'][:,None]);free=p<0
   f.check(np.array_equal(whole,truth.all(-1))and whole.sum(0).tolist()==metr['whole'],'raw literal/true label/report consistency')
   metric_clock=metr.get('clock',metr.get('native_clock'))
   f.check(metric_clock['n_chains']==1 and metric_clock['microsteps']==128 and metric_clock['actual_alpha']==0,
        'not actual native alpha0 one trace through max K128')
   q=whole[:,indices];by.append(q)
   strata[f'm{m}-{label}']={'whole':q.sum(0).tolist(),'clauses':clause[:,indices].sum((0,2)).tolist(),
       'free_bits':(truth[:,indices]&free[:,None]).sum((0,2)).tolist(),'clauses_denom':48*m,'free_bits_denom':int(free.sum())}
   full_by_k+=q.sum(0)
   by_view[label]=[x+y for x,y in zip(by_view[label],q.sum(0).tolist(),strict=True)]
  case_all[m]=np.stack(by,axis=1)
 count=int(full_by_k.sum())
 return ({'actor':'strm','seed':seed,'frozen_weight_sha':w['weight_sha'],'recorded_native_step':1280,'whole_by_K':dict(zip(map(str,K),full_by_k.tolist())),
          'exact_macrowhole_count':count,'exact_macrowhole_denom':1296,'exact_macrowhole_percent':100*count/1296,'case_geometries':144,'model_presentations':432,
          'per_pin_whole_K32_K64_K128':by_view,'device_readout_pass_on_original_native_cpu_only':True,'grade_source_ref':str(j).removesuffix('.json'),
          'grade_sha':jh,'raw_sha':rh,'strata':strata},case_all,mf|{'tape_sha':mf.get('tape_sha',w.get('shape_stage_manifest_sha'))})
def paired_trial():
 all_stats={};all_arr={};mm={}
 for seed in (29,53):
  all_stats[str(seed)]={}
  for k in C:
   u,v,t=read_ref(seed,k);all_stats[str(seed)][k]=u;all_arr[seed,k]=v;mm[seed,k]=t
 # Verify the existing exact seed53 curricula keep batch IDs, RHS/labels,
 # observed views and per-update RNG draws paired within n; only K changes.
 path=f.T/'fit_native.py'; tree=ast.parse(path.read_text())
 piece=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name=='draw')
 ns=dict(np=np,hashlib=hashlib,STAGES=(160,320,640,1280,2560),B=8,
         SHAPES=M,TAPES={'short':(16,22),'long':(28,36)},check=f.check)
 exec(compile(ast.Module(body=[piece],type_ignores=[]),str(path),'exec'),ns)
 draw=ns['draw']; same=[]
 for n in (12,24):
  placeholder={m:{'A':range(1024)}for m in M[n]}
  aa,as0=draw(53,n,'long',placeholder);bb,bs0=draw(53,n,'short',placeholder)
  f.check(as0==mm[53,f'n{n}-long']['tape_sha']and bs0==mm[53,f'n{n}-short']['tape_sha'],'numeric train tape hash mismatch in same seed53 pair')
  f.check(all(u[0]==v[0]and np.array_equal(u[1],v[1])and np.array_equal(u[2],v[2])and u[4]==v[4] and u[3]!=v[3]
     for u,v in zip(aa,bb,strict=True)), 'same seed53 planned batches/visibility/stochastic start differed outside prescribed K')
  same.append({'n':n,'n_full_prelocked_recipe_draws':len(aa),'observed_i1280':1280,'long_tape_sha':as0,'short_tape_sha':bs0,
               'same_batch_m_order_row_indices_views_and_per_draw_RNG_keys':True,'only_K_short_vs_long_changes':True})
 # Paired named geometry resampling, nested views and K kept within each block.
 # Counts remain exact; CIs descriptive for this fixed DEV cohort, never fit-seed CIs.
 g=np.random.default_rng(53531224)
 bootstrap={m:g.integers(0,48,size=(4096,48))for n in (12,24)for m in M[n]}
 samp={};diff={};pairs={}
 for seed in (29,53):
  vals={}
  pairs[str(seed)]={}
  for n in (12,24):
   ap={}
   for m in M[n]:
    t=all_arr[seed,f'n{n}-short'][m];l=all_arr[seed,f'n{n}-long'][m]
    D=t.astype(np.int16)-l.astype(np.int16);ap[m]=D.mean((1,2))
    for j,v in enumerate(V):
     for i,k in enumerate(K):
      x0,x1=l[:,j,i],t[:,j,i]
      pairs[str(seed)][f'n{n}-m{m}-{v}-K{k}']={'both':int((x0&x1).sum()),'short_only':int((~x0&x1).sum()),'long_only':int((x0&~x1).sum()),'neither':int((~x0&~x1).sum())}
   vals[n]=100*float(np.concatenate(list(ap.values())).mean())
   samp[seed,n]=100*np.stack([x[bootstrap[m]].mean(1)for m,x in ap.items()]).mean(0)
  t=samp[seed,12]-samp[seed,24];diff[str(seed)]={'n12_short_minus_long_pp':vals[12],'n24_short_minus_long_pp':vals[24],
      'size_by_shortness_DID_pp':vals[12]-vals[24],
      'geometry_bootstrap_CI95_n12':np.quantile(samp[seed,12],[.025,.975]).tolist(),
      'geometry_bootstrap_CI95_n24':np.quantile(samp[seed,24],[.025,.975]).tolist(),
      'geometry_bootstrap_CI95_DID':np.quantile(t,[.025,.975]).tolist()}
 repo={}
 for c,_,_ in f.ACT:
  d=f.get(A/c/'TERMINAL-FIT.json')
  q=d['progress']; repo[c]={k:q[k]for k in ('steps','optimizer_cpu_s','optimizer_wall_s','labels_seen','formulas','actual_module_invocations','physical_updates','clause_hist','view_hist')}
 out=dict(scope='GraphSTRM native two seed-specific factorial blocks; existing alpha0 random DEV only, never held/chain',
   primary_did_definition='100*(n12(short-long)-n24(short-long)), equal weight across independent geometry, density, correlated pin and K32/64/128',
   training_passes_short=[16,22],training_passes_long=[28,36],max_schedule_2560_stop_i1280=True,
   shared_eval_inference_K=K,whole_denominator_per_cell=1296,independent_geometries_per_n=144,nested_views_per_geometry=3,
   comparison={'same_exact_named_case_by_m_view_rule_for_8_cells':True,
               'native_random_fixture_same_per_n_across_both_seeds':True,
               'not_pure_depth_because_native_training_compute_differs_at_equal_updates':True,
               'not_independent_seeds_from_witness_reads':False,
               'bootstraps_4096_stratified_by_m_geometry_pairs_shared_within_both_seeds':True,
               'fixed_DEV_not_selected_test':True,'no_new_held_or_TRAIN_score_in_primary':True},
   straight_scores=all_stats,seedwise_short_minus_long=diff,case_level_paired_counts=pairs,seed53_exact_training_draw_match=same,
   seed53_actual_new_training_clocks=repo,seed53_preexisting_fourth_anchor_unchanged_sha=f.H_OLDSTAGE,
   seed53_minus_seed29_size_by_shortness_interaction_pp=diff['53']['size_by_shortness_DID_pp']-diff['29']['size_by_shortness_DID_pp'])
 return out
if __name__=='__main__':
 ans=paired_trial();f.put(A/'FACTORIAL-PRIMARY-COLD-v2.json',ans)
 print('S53_STRM_FACTORIAL_PRIMARY_REAL',f.h(A/'FACTORIAL-PRIMARY-COLD-v2.json'),json.dumps(ans['seedwise_short_minus_long'],sort_keys=True),flush=True)
 for seed in ('29','53'):
  print('SEED',seed,{k:(v['whole_by_K'],v['exact_macrowhole_count'],v['exact_macrowhole_percent'])for k,v in ans['straight_scores'][seed].items()},flush=True)
