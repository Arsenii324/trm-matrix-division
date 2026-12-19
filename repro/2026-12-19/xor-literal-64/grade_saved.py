#!/usr/bin/env python3
"""Independent legality grade of stored literal n16 covers; no torch or model imports."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import argparse,hashlib,json
import numpy as np
P=Path(__file__).resolve().parent
SEEDS=(11,29,53);TICKS=(16,21,32,42,63,64,84);LEG=(21,84,168,336)
CELLS=('fan1','fan3','fan6','rnd8','rnd14','rnd20','pair1','pair2','pair4')
PORTABLE_SHA='6c7a956ba60ef258967ec5123af3bac75f617a735623c2bd81b7a96cc1074179'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p):return json.loads(Path(p).read_text())
def sha_bytes(x):return hashlib.sha256(x).hexdigest()
def arr(raw):
 with np.load(BytesIO(raw),allow_pickle=False)as v:return dict(v)
def npf(path):return arr(Path(path).read_bytes())
def pct(k,n):return 100*k/n
def sg(x):return {str(j):v for j,v in x.items()}
def cold(p,portable,seeds):
 lock=js(p/'LOCK.json')
 assert sha(p/'run_native.py')==lock['driver_sha256'] and sha(p/'PLAN.md')==lock['plan_sha256']
 man=lock['files']; prove=p/'original'/'data'/'new.npz'
 if prove.exists():
  def readfile(name):return (p/'original'/name).read_bytes()
 elif portable.exists():
  assert sha(portable)==PORTABLE_SHA
  z=ZipFile(portable)
  def readfile(name):return z.read(name)
 else: raise FileNotFoundError("missing proof original/data/new.npz or the exact original portable archive")
 rc=readfile('data/new.npz');assert sha_bytes(rc)==man['data/new.npz']
 x=arr(rc);a,b,k,xid,cell=[x[j]for j in ('A','b','known','ids','cell')];N=len(xid);active=b>=0;known=k>=0
 rows=a.sum(2); nrow=active.sum(1); assert N==432 and len(set(xid))==N and a.shape==(N,20,16) and (rows[active]==3).all() and (rows[~active]==0).all()
 assert all((nrow[cell==ix]==nrow[cell==ix][0]).all() and (known.sum(1)[cell==ix]==known.sum(1)[cell==ix][0]).all() for ix in range(9))
 selectors={'all':np.full(N,True),**{c:cell==i for i,c in enumerate(CELLS)}}
 assert [int(sel.sum()) for sel in selectors.values()]==[432]+[48]*9
 # Reconstruct each signed row directly; code points other than 2/3 are not Boolean.
 shifts=np.arange(16,dtype='u4')
 rowm=(a.astype('u4')<<shifts).sum(2,dtype='u4')
 parity=np.array([i.bit_count()&1 for i in range(65536)],dtype='u1')
 # Verify the named branch/unique-count groups from physical bytes, not a held answer file.
 branch_shapes=( (1,1,1,1,1,1),(3,3),(6,) )
 count_bins={}
 for name,expected in zip(('fan1','fan3','fan6','pair1','pair2','pair4'),(1,1,1,1,2,4)):
  cs=[]
  for i in np.flatnonzero(selectors[name]):
   free=np.flatnonzero(~known[i]);assert free.size==6 and (0<=k[i,known[i]]).all()
   perms=np.arange(64,dtype='u4')
   words=((k[i,known[i]].astype('u4')<<shifts[known[i]]).sum(dtype='u4')
       + ((((perms[:,None]>>np.arange(6,dtype='u4'))&1)<<shifts[free]).sum(1,dtype='u4')))
   n=int(((parity[rowm[i,active[i],None]&words[None]]==b[i,active[i],None]).all(0)).sum())
   assert n==expected,(name,i,n,expected)
   cs.append(n)
   if name.startswith('fan'):
    comps=[{int(j)} for j in free]
    for row in a[i,active[i]]:
     hit={int(j) for j in free if row[j]}
     old=[s for s in comps if s&hit]
     if old:comps=[s for s in comps if not s&hit]+[set.union(*old)]
    assert tuple(sorted(map(len,comps)))==branch_shapes[('fan1','fan3','fan6').index(name)]
  count_bins[name]=dict(N=len(cs),verified_distinct_witness_count=expected)
 def verdict(ids,restore):
  I=ids.astype('i2')-2
  if restore:I=np.where(known,k,I)
  okbit=(I==0)|(I==1);some=~okbit.all(1)
  guessed=((np.where(okbit,I,0).astype('u4')<<shifts).sum(1,dtype='u4'))
  invalid=((~okbit).astype('u4')<<shifts).sum(1,dtype='u4')
  pinned=((I==k)|~known).all(1)
  eq=(parity[rowm&guessed[:,None]]==b)&((rowm&invalid[:,None])==0)
  succeeded=okbit.all(1)&pinned&(eq|~active).all(1)
  # row metric independently includes each supplied equation exactly once; no padded row denominator.
  return succeeded,some,pinned,(eq&active).sum(1),(I==0).all(1),(I==1).all(1)
 def grade_ids(ids):
  assert (ids>=0).all() and (ids<20).all() and ids.shape==(N,16)
  whole={};vv={}
  for mode in ('raw','copied'):
   ok,some,pi,rv,z,o=verdict(ids,mode=='copied'); vv[mode]=ok
   row={}
   for group,m in selectors.items():
    c=int(ok[m].sum()); n=int(m.sum());rr=int(rv[m].sum());rn=int(nrow[m].sum())
    row[group]={'success':c,'N':n,'success_pct':pct(c,n),'valid_equations':rr,'N_equations':rn,'equation_pct':pct(rr,rn),
      'invalid_id_rows':int(some[m].sum()),'all_givens_correct':int(pi[m].sum()),'all_zero_rows':int(z[m].sum()),'all_one_rows':int(o[m].sum())}
   whole[mode]=row
  return whole,vv
 all_scores={};deltas={};base_meta={}
 for s in seeds:
  fn=f'mac-s{s}';rc=js(p/f'{fn}.json');packed=p/f'{fn}.npz';r=npf(packed)
  assert sha(packed)==rc['result_sha256'] and rc['data_sha256']==man['data/new.npz']
  assert (rc['native_batched_block_invocations'],rc['board_block_invocations'],rc['fixture_model_batch_calls'])==(2268,36288,168)
  assert np.array_equal(r['ids'],xid) and np.array_equal(r['cell'],cell) and r['microsteps'].tolist()==list(TICKS)
  assert r['native_all_vocab_id'].shape==(len(TICKS),N,16)
  oldf=f'raw/new-{s}.npz';ob=readfile(oldf);assert sha_bytes(ob)==rc['archive_raw_sha256']==man[oldf]
  old=arr(ob);assert np.array_equal(old['ids'],xid) and np.array_equal(old['cell'],cell) and old['depths'].tolist()==[1,4,8,16]
  assert str(old['weight_sha'])==str(r['checkpoint_sha256'])==rc['weight_sha256']==man[f'weights/s{s}.pt']
  assert int(r['batch_wall_seconds'].size)==27 and (r['batch_process_cpu_seconds']>0).all() and (r['batch_wall_seconds']>0).all()
  for i,t in enumerate((21,84)):
   y=r['native_all_vocab_id'][TICKS.index(t)];o=old['native_output_ids'][i];diff=(y!=o);assert np.array_equal(diff,r['native_vs_archived_by_case'][i]);o2=rc['native_archived_raw_id_difference'][str(t)]
   assert (int(diff.any(1).sum()),int(diff.sum()))==(o2['rows'],o2['output_tokens'])
  fx=rc['fixture']['native_vs_split_same_device'];assert len(fx)==4 and all(v['hidden_equal'] and v['full_vocab_at_bit_sites_equal'] and v['token_mismatch']==0 for v in fx.values())
  nt,lt={},{};vvs={}
  for j,y in zip(TICKS,r['native_all_vocab_id']):
   nt[j],vvs[j]=grade_ids(y)
  for j,y in zip(LEG,old['native_output_ids']):lt[j]=grade_ids(y)[0]
  pairs={}
  for lo,hi in ((16,64),(21,64),(32,64),(63,64),(64,84),(21,84)):
   both={}; low=r['native_all_vocab_id'][TICKS.index(lo)];high=r['native_all_vocab_id'][TICKS.index(hi)];same=low==high
   for mode in ('raw','copied'):
    pv=vvs[lo][mode];nv=vvs[hi][mode];eq=(same|known) if mode=='copied' else same
    both[mode]={n:{'gain':int((~pv&nv&m).sum()),'loss':int((pv&~nv&m).sum()),'same_valid':int((pv&nv&m).sum()),'same_invalid':int((~pv&~nv&m).sum()),
                    'N':int(m.sum()),'n_cases_with_different_printed_words':int((~eq[m].all(1)).sum()),'n_different_printed_ids':int((~eq[m]).sum())}
                 for n,m in selectors.items()}
   pairs[f'{lo}->{hi}']=both
  all_scores[str(s)]={'mac':sg(nt),'legacy_archive':sg(lt),
    'whole_witness_valid_row_mask_by_tap':{str(j):{m:np.packbits(v,bitorder='little').tobytes().hex()for m,v in u.items()}for j,u in vvs.items()}}
  base_meta[str(s)]={'raw_array_sha256':sha(packed), 'receipt_sha256':sha(p/f'{fn}.json'),
    'weight_sha256':rc['weight_sha256'],'legacy_outputs_sha256':rc['archive_raw_sha256'],'mac_archived_argmax_disagreements':rc['native_archived_raw_id_difference'],
    'production_wall_s':rc['production_wall_s'],'production_blocks_batched':rc['native_batched_block_invocations'],
    'production_blocks_per_board':84,'production_block_board_calls':rc['board_block_invocations'],
    'production_process_cpu_s':rc['production_process_cpu_s'],'whole_process_wall_s':rc['whole_wall_s'],'fixture_process_cpu_s':rc['fixture']['fixture_process_cpu_seconds'],
    'torch_version':rc['pytorch'],'nice':rc['nice'],'threads':rc['threads']}
  deltas[str(s)]=pairs
 return {'input_data_sha256':man['data/new.npz'],'archived_native_source_sha256':man['source/train.py'],'exact_membership_count':N,'seeds':list(seeds),
    'cohorts':{g:{'N':int(sel.sum()),'clause_count_values':np.unique(nrow[sel]).astype(int).tolist(),'pins_values':np.unique(known.sum(1)[sel]).astype(int).tolist()} for g,sel in selectors.items()},
    'fixed_pinned_subgroups_checked_directly':count_bins,'data_archive_sha256':PORTABLE_SHA,'variant':'literal L0 stock source STRM; frozen source M and token codec, no fit','times_mac_microsteps':list(TICKS),
    'times_old_archive_microsteps':list(LEG),'historical_temporal_points_are_not_mac_rollouts':True,
    'grading':'Signed printed row check, full vocab 0/1 IDs=2/3; copied grade restores only the originally observed positions. No labels.',
    'separate_weight_seeds_not_independent_board_replicates':True,'previously_scored_board_bank_not_new_holdout':True,
    'source_custody_and_actual_cost':base_meta,'scores':all_scores,'paired':deltas}
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=P);a.add_argument('--archive',type=Path,default=P.parent/'SAPFIR-STRM-source-noiseless-16.zip');a.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS);b=a.parse_args()
 print(json.dumps(cold(b.root,b.archive,b.seeds),sort_keys=True,ensure_ascii=False,separators=(',',':')))
