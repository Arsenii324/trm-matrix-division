"""Recompute exact held whole witness and far bit, independently from native K128 raw."""
from pathlib import Path
import csv,hashlib,json,math,os
import numpy as np
R=Path(__file__).resolve().parents[2]; D=R/'artifacts/E11/wider-H12-H24-H64'; P=D/'exact-128'
PRI=D/'every-update'; H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); READ=lambda p:json.loads(p.read_bytes())
S=tuple(map(int, __import__("os").environ["SAPFIR_FIT_IDS"].split(","))); N=('strm','attention','pairs'); SH=(12,24,64); C=64
LEGACY='85319bc180b7f6216eaed2ba8786e94d55beecd37e17439b1f7cb467a8da1581'
def hist(a):
    assert a.ndim==2 and a.shape[1]==128
    idx=np.where(a.any(1),a.argmax(1)+1,129)
    return np.bincount(idx,minlength=130)[1:].tolist()
def moves(q):
    R64=q[:,63];R128=q[:,-1];p=q[:,64:]
    g=(~R64)&R128;l=R64&~R128
    cycles=(~p).any(1)&p.any(1)
    ever=(~R64)&p.any(1)
    un=(R64&(~p).any(1))
    first64=(~q[:,:64].any(1))&p.any(1)
    return dict(K64=int(R64.sum()),K128=int(R128.sum()),paired_lost_64_to_128=int(l.sum()),
           paired_gained_64_to_128=int(g.sum()),initial64_failed_but_any_after64_correct=int(ever.sum()),
           first_ever_correct_only_after64=int(first64.sum()),K64_correct_but_drops_any_after64=int(un.sum()),
           K64_correct_any_drop_but_recovers_at128=int((un&R128).sum()),ever_correct_any_step=int(q.any(1).sum()),
           after64_both_correct_and_incorrect=int(cycles.sum()),first_correct_hist_R1_to_R128_last_is_censored=hist(q),
           first_sustained_ones_hist_R1_to_R128_last_is_censored=hist(np.logical_and.accumulate(q[:,::-1],axis=1)[:,::-1]))
def records(raw,truth,path,A,rhs,known):
    n=len(known); h=A.shape[1];width=known.shape[1]
    assert raw.shape==(n,2,128,width) and np.isfinite(raw).all()
    # Independent parity verifier: each actual row's three bits, XOR reduction, not original numeric parity solver.
    i,j,k=np.where(A)
    assert np.array_equal(i,np.repeat(np.arange(n),h*3)) and np.array_equal(j,np.tile(np.repeat(np.arange(h),3),n))
    reg=k.reshape(n,h,3)
    board=np.where(known[:,None,None]<0,raw>0,known[:,None,None]).astype(np.uint8)
    constraint_bits=np.take_along_axis(board[:,:,:,None,:],reg[:,None,None,:,:],axis=-1)
    sat=(np.bitwise_xor.reduce(constraint_bits,axis=-1)==rhs[:,:,None,:]).all(-1)
    assert np.array_equal(sat,(board==truth[:,:,None,:]).all(-1))
    go=np.take_along_axis(raw,path[:,None,None,:],axis=-1)
    answer=np.take_along_axis(truth,path[:,None,:],axis=-1)
    correct=((go>0)==answer[:,:,None,:]).all(1)
    left=go[:,0].astype(np.float64);right=go[:,1].astype(np.float64)
    numeric=np.abs(left-right)>1e-4+1e-5*np.maximum(np.abs(left),np.abs(right))
    assert np.array_equal(correct.all(-1),sat.all(1))
    return dict(whole=sat.all(1),far=correct[:,:,-1],joint=correct,numeric=numeric,sign_flip=(go[:,0]>0)!=(go[:,1]>0))
def main():
 plan=READ(P/'plan.json');actual=READ(P/'complete.json');src=READ(D/'input-only.json')
 assert H(P/'plan.json')==actual['plan'] and H(PRI/'complete.json')==LEGACY==plan['old_native_K64']
 assert actual['step_count']==128 and actual['one_continuous_rollout']
 ancestor=READ(PRI/'complete.json')
 data={};row_list=[]; total=0; raw_count=0;rho=[]
 for h in SH:
    inp=D/f'H{h}-inputs.npz';assert H(inp)==src['primary_inputs'][str(h)]['data_sha']
    with np.load(inp,allow_pickle=False) as t:A,rhs,K,y,p,ids=(t[h] for h in ('A','b','known','truth','path','ids'))
    assert y.shape==(64,2,2*h+1)
    data[str(h)]={}
    for m in N:
       actors=[]; summary={};times={}
       for s in S:
          k=f'H{h}-{m}-{s}'; rf=P/f'{k}.npz'; j=rf.with_suffix('.json')
          old=PRI/rf.name; o=old.with_suffix('.json')
          rec=READ(j); oldrec=READ(o)
          assert H(j)==actual['actual_K128_shape_preserving_raw'][k] and H(rf)==rec['raw']
          assert H(o)==ancestor['actual_physical_all_seeds'][k] and H(old)==oldrec['raw']==rec['old_output_sha']
          assert rec['K1_to_K64_equal_all_raw_float_values'] and rec['continuous_not_restarted'] and rec['plan']==actual['plan']
          assert rec['weights']==oldrec['weights'] and rec['alpha']==oldrec['alpha']
          with np.load(rf,allow_pickle=False) as f:margins=f['margin']; assert np.array_equal(f['ids'],ids)
          with np.load(old,allow_pickle=False) as f:
              b=f['margin'];assert np.array_equal(f['ids'],ids) and np.array_equal(b,margins[:,:,:64])
              assert b.size==rec['old_raw_values_exact'];raw_count+=int(b.size)
          x=records(margins,y,p,A,rhs,K);actors.append(x)
          total+=x['whole'].size*2
          summary[str(s)]={k:moves(x[k]) for k in ('whole','far')}
          times[str(s)]=dict(K128_real_CPU_sec=sum(q['cpu'] for q in rec['per_view']),
             K128_wall_sec_while_shared=sum(q['wall'] for q in rec['per_view']),
             real_cpu_updates_batched=sum(q['actual_module_calls'] for q in rec['per_view']),
             K64_prefix_same_run_CPU_in_block_or_level=sum(q['measured_CPU_time_in_level_or_block']['64'] for q in rec['per_view']),
             K128_same_run_CPU_in_block_or_level=sum(q['measured_CPU_time_in_level_or_block']['128'] for q in rec['per_view']))
       u={}
       for k in range(128):
          record=dict(whole_both_correct_per_seed=[int(o['whole'][:,k].sum()) for o in actors],
            far_both_correct_per_seed=[int(o['far'][:,k].sum()) for o in actors],
            correct_both_by_distance_per_seed=[o['joint'][:,k].sum(0).tolist() for o in actors],
            detectable_numeric_by_distance_per_seed=[o['numeric'][:,k].sum(0).tolist() for o in actors],
            sign_flipped_by_distance_per_seed=[o['sign_flip'][:,k].sum(0).tolist() for o in actors])
          a=sum(record['whole_both_correct_per_seed']); b=sum(record['far_both_correct_per_seed'])
          row_list.append((h,m,k+1,192,a,a*100/192,b,b*100/192))
          u[str(k+1)]=record
       data[str(h)][m]=dict(actual_R=u,loss_gain_per_fit=summary,native_physical_cost_by_seed=times)
 assert raw_count==actual['old_K1_to_K64_exact_count']==14966784 and total==442368
 result=dict(plan=H(P/'plan.json'),complete=H(P/'complete.json'),source=H(Path(__file__)),
    original_raw_K1_to_K64_completely_reproduced=raw_count,independent_ternary_witnesses_checked=total,
    a_model_seed_is_not_an_independent_geometry=True,denominator_each_h_model_step=192,
    actual_horizons='1..128 inclusive, raw uninterrupted; right censor at129',data=data)
 proof=P/'independent-K128-propagation-cold.json'
 with proof.open('x') as out:json.dump(result,out,sort_keys=True,allow_nan=False);out.write('\n');out.flush();os.fsync(out.fileno())
 with (P/'whole-far-valid-every-step-128.csv').open('x') as out:
    w=csv.writer(out);w.writerow(('equations_H','model','physical_K','paired_geometries_times_seeds','whole_both_count','whole_both_percent','far_both_count','far_both_percent'));w.writerows(row_list)
 print('E11 K128 independent proof',H(proof),raw_count,total,flush=True)
 for h,a in data.items():
    for m,b in a.items():
       v=b['actual_R'];c=b['loss_gain_per_fit']
       print(h,m,[(k,sum(v[str(k)]['far_both_correct_per_seed']),sum(v[str(k)]['whole_both_correct_per_seed'])) for k in (64,80,96,112,128)],
          'lost/gained far',[(s,c[str(s)]['far']['paired_lost_64_to_128'],c[str(s)]['far']['paired_gained_64_to_128']) for s in S],flush=True)
if __name__=='__main__':main()
