"""Independent integer witnesses, physical first responses and survival for E11-W."""
from pathlib import Path
import hashlib,json,os
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; D=ROOT/'artifacts/E11/wider-H12-H24-H64'; P=D/'every-update'
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
READ=lambda p:json.loads(p.read_bytes())
N=('strm','attention','pairs'); S=tuple(map(int, __import__("os").environ["SAPFIR_FIT_IDS"].split(","))); SH=(12,24,64)
ANCHOR=(2,4,8,12,16,24,32,48,64)
def hist(t):
    return np.bincount(t.ravel(),minlength=66)[1:].tolist()
def first(r):
    assert r.ndim==3 and r.shape[1]==64
    return np.where(r.any(1),r.argmax(1)+1,65)
def ci(g):
    g=g.mean(0)
    rng=np.random.default_rng(20261219103027)
    z=rng.integers(len(g),size=(2048,len(g)))
    return (np.quantile(g[z].mean(1),[.025,.975])*100).tolist()
def only_end_series(records,n):
    t=np.stack([r[:,n-1] for r in records])
    return dict(first_hist_1_to_64_then_censored=hist(t),
       ever_per_seed=(t<65).sum(1).tolist(),earliest_10pct=first_at(t,.10),earliest_50pct=first_at(t,.50),
       earliest_90pct=first_at(t,.90))
def first_at(t,frac):
    f=np.bincount(t.ravel(),minlength=66)
    v=np.flatnonzero(np.cumsum(f)>=np.ceil(t.size*frac))
    return int(v[0]) if len(v) and v[0]<=64 else None
def distributions(con,flips,margin):
    a=first(con);f=first(flips);r=first(margin)
    s=first(np.logical_and.accumulate(con[:,::-1],axis=1)[:,::-1])
    return a,f,r,s
def main():
 plan=READ(P/'plan.json');done=READ(P/'complete.json');src=READ(D/'input-only.json')
 assert H(P/'plan.json')==done['lock'] and H(D/'input-only.json')==plan['input_only'] and plan['real_captured_updates']==list(range(1,65))
 assert plan['score_margin_threshold']=={'atol':1e-4,'rtol':1e-5}
 assert len(done['actual_physical_all_seeds'])==27 and done['same_EBR_starts']
 g={}
 all_count=0;truth_count=0
 for h in SH:
    p=D/f'H{h}-inputs.npz'; assert H(p)==src['primary_inputs'][str(h)]['data_sha']
    width=2*h+1
    with np.load(p,allow_pickle=False) as t:A,u,k,y,path,root,ids=(t[n] for n in ('A','b','known','truth','path','root','ids'))
    n=len(A)
    assert n==64 and A.shape==(n,h,width) and k.shape==(n,width) and ((k<0).sum(-1)==h).all()
    assert y.shape==(n,2,width) and np.unique(ids).size==n*2
    # Bitwise XOR via each real ternary row, independent of stored scalar dot-product reduction.
    a,b,c=np.where(A)
    assert len(c)==n*h*3 and np.array_equal(a,np.repeat(np.arange(n),h*3)) and np.array_equal(b,np.tile(np.repeat(np.arange(h),3),n))
    tri=c.reshape(n,h,3)
    gold=np.take_along_axis(y[:,:,None,:],tri[:,None,:,:],axis=-1)
    assert np.array_equal(np.bitwise_xor.reduce(gold.astype('uint8'),axis=-1),u)
    assert ((k[:,None]<0)|(y==k[:,None])).all()
    assert np.array_equal(y[:,0]!=y[:,1],k<0)
    assert np.array_equal(np.take_along_axis(y[:,0]!=y[:,1],path,axis=-1),np.ones((n,h),bool))
    diff=u[:,0]!=u[:,1]
    assert (diff.sum(1)==1).all() and diff[np.arange(n),root].all()
    g[str(h)]={}
    for m in N:
      obs=[]
      for s in S:
        ident=f'H{h}-{m}-{s}'; rf=P/f'{ident}.npz'; r=READ(rf.with_suffix('.json'))
        assert r['plan']==done['lock'] and r['raw']==H(rf) and H(rf.with_suffix('.json'))==done['actual_physical_all_seeds'][ident]
        assert r['one_continued_nested_rollout'] and r['same_start_in_both_literal_views']
        with np.load(rf,allow_pickle=False) as f:
          z=f['margin']; assert np.array_equal(f['ids'],ids)
        assert np.isfinite(z).all() and z.shape==(n,2,64,width)
        bb=np.where(k[:,None,None,:]<0,z>0,k[:,None,None,:]).astype(np.uint8)
        actual=np.take_along_axis(bb[:,:,:,None,:],tri[:,None,None,:,:],axis=-1)
        legal=(np.bitwise_xor.reduce(actual,axis=-1)==u[:,:,None,:]).all(-1)
        board_exact=(bb==y[:,:,None,:]).all(-1)
        assert np.array_equal(legal,board_exact)
        m1=np.take_along_axis(z,path[:,None,None,:],axis=-1)
        gb=np.take_along_axis(y,path[:,None,:],axis=-1)
        bits=(m1>0)
        good=(bits==gb[:,:,None,:]).all(1); flip=(bits[:,0]!=bits[:,1])
        absdelta=np.abs(m1[:,1].astype(np.float64)-m1[:,0])
        tolerant=absdelta > plan['score_margin_threshold']['atol'] + plan['score_margin_threshold']['rtol']*np.maximum(
                  np.abs(m1[:,0]).astype(np.float64),np.abs(m1[:,1]).astype(np.float64))
        f0,f1,f2,f3=distributions(good,flip,tolerant)
        assert np.all(~good|flip)
        all_count+=legal.size;truth_count+=int(gb.size)
        obs.append(dict(joint=good,flip=flip,tol=tolerant,whole=legal.all(1),at_time=(f0,f1,f2,f3),physical=r['per_view'],max=absdelta.max((0,2))))
      j=np.stack([a['joint'] for a in obs]); w=np.stack([a['whole'] for a in obs]); ff=np.stack([a['flip'] for a in obs]);tol=np.stack([a['tol'] for a in obs])
      cap={}
      firsts={}
      for d in range(1,h+1):
        firsts[str(d)]=dict(
          first_joint_correct=only_end_series([a['at_time'][0] for a in obs],d),
          first_any_sign_flip=only_end_series([a['at_time'][1] for a in obs],d),
          first_numeric_margin_response=only_end_series([a['at_time'][2] for a in obs],d),
          first_sustained_joint_correct=only_end_series([a['at_time'][3] for a in obs],d),
          lost_joint_from_K32_at_K64_per_seed=(j[:,:,31,d-1]&~j[:,:,63,d-1]).sum(1).tolist(),
          gained_joint_from_K32_at_K64_per_seed=(~j[:,:,31,d-1]&j[:,:,63,d-1]).sum(1).tolist(),
          ever_joint_but_absent_at_K64_per_seed=(j[:,:,:,d-1].any(-1)&~j[:,:,63,d-1]).sum(1).tolist())
      for t in range(1,65):
        q=t-1; qj=j[:,:,q]; qf=ff[:,:,q]; qr=tol[:,:,q]
        item=dict(every_depth_joint_correct_per_seed=qj.sum(1).tolist(),every_depth_raw_sign_flip_per_seed=qf.sum(1).tolist(),
             every_depth_numeric_response_per_seed=qr.sum(1).tolist(),far_both_correct_per_seed=qj[:,:,-1].sum(1).tolist(),
             whole_both_correct_per_seed=w[:,:,q].sum(1).tolist(),
             far_both_correct_any_earlier_per_seed=j[:,:,:t,-1].any(-1).sum(1).tolist())
        if t in ANCHOR:item['far_ci95_conditional_on_fits_pct']=ci(qj[:,:,-1])
        cap[str(t)]=item
      g[str(h)][m]=dict(actual_board_updates=cap,first_distributions_every_depth=firsts,
            actual_native_recorded_two_view_cost_by_seed={str(s):a['physical'] for s,a in zip(S,obs,strict=True)})
 p=P/'independent-propagation-cold.json'
 with p.open('x') as out:
    json.dump(dict(all=g,self_sha=H(Path(__file__)),trace_hash=H(P/'complete.json'),all_actual_physical_steps=64,
     independent_geometries_per_H=64,fixed_seeds=S,censored=65,all_sign_boards_independently_check_equal_true=int(all_count),
     independent_tensor_word_checks_no_greed=truth_count,first_response_threshold=plan['score_margin_threshold'],
     readout_bias_vs_correct_difference_held_out=True,case_bootstrap_by_geometry_conditional_on_fixed_fit_seeds=True),
     out,sort_keys=True,allow_nan=False);out.write('\n');out.flush();os.fsync(out.fileno())
 print('E11-W independent exact physical flow',H(p),p.stat().st_size,all_count,flush=True)
 for h,methods in g.items():
    for m,x in methods.items():
       cap=x['actual_board_updates']; ff=x['first_distributions_every_depth'];z=ff[h]
       choose=[1,4,8,12,int(h)//2,int(h)];choose=sorted({d for d in choose if d<=int(h)})
       carry=[(d,ff[str(d)]['first_numeric_margin_response']['earliest_50pct'],ff[str(d)]['first_joint_correct']['earliest_50pct']) for d in choose]
       print(h,m,'at R',[(t,sum(cap[str(t)]['far_both_correct_per_seed']),sum(cap[str(t)]['whole_both_correct_per_seed'])) for t in (12,24,32,48,64)],
         'positions median numeric/correct',carry,'ever',z['first_joint_correct']['ever_per_seed'],'end',cap['64']['far_both_correct_per_seed'],
         'mixed instability',z['lost_joint_from_K32_at_K64_per_seed'],z['gained_joint_from_K32_at_K64_per_seed'],flush=True)
if __name__=='__main__':main()
