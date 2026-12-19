"""Numerical R25 output only, never ranks or reads stored truth. Exact selection required."""
import argparse, fcntl, hashlib, os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import fit_native as f
import grade_dev as g
import l19_infer as v
from bench_bank import check,read,sha,put,savez
CAPS=(1,2,4,8,12,16,24,32,48,64,96,128,160)
R=f.W

def ref(path):
    check(path.is_file() and path.is_relative_to(R),'numeric leaf not in designated private result root')
    return {'file':str(path.relative_to(R)),'sha256':sha(path)}

def verify(blob):
    raw=Path(blob['file'])
    check(not raw.is_absolute() and '..' not in raw.parts,'reference must be a relative project member')
    z=(R/raw).resolve()
    check(z.is_file() and z.is_relative_to(R) and sha(z)==blob['sha256'],'immutable project artifact mismatch')
    return z

def authority(sel,h,panel,fit,expected):
    check(sha(sel)==expected,'hold cannot open before exact frozen DEV selection hash')
    j=read(sel)
    check(j['role']=='dev-selection' and j['held_inputs_not_read_before_fit_selection'] is True
          and j['source']==f.code_sources() and 'held' not in j.get('qualifying_roles',[]),'selection role')
    check(fit in j['frozen_fit_ids'] and fit in j['fit_specs'],'unknown or not independently selected fit')
    q=read(h)
    check(q['role']=='held' and q['selection_sha']==expected and panel in q['panels'],'not the actual post-selection held register')
    z=q['panels'][panel]
    check(q['inputs'][panel]==z['inputs']['sha256'],'unregistered test input')
    code=j['fit_specs'][fit]
    weights=verify(code['stage'])
    check((code['actor'],code['seed'])==(read(weights)['manifest']['actor'],read(weights)['manifest']['seed']),
          'selector foreign actor/seed')
    alpha=code['alpha']
    check(alpha in {'strm':(0,),'attention':(48,64),'pairs':(32,48)}[code['actor']],'unknown selected inference scale')
    return z,code,weights

def input_only(path,pspec):
    n,m,w=[pspec[k]for k in ('n_active','m_actual','ambient')]
    check(w in (81,129) and pspec['kind'] in ('random','chain'),'invalid fixed finite panel')
    if pspec['kind']=='chain':
        check(m in (6,12,18,24,30,36,48,64) and n==2*m+1,'unregistered chain geometry')
        check(w==129 or m<=36,'actual insufficient ambient path width')
    else:
        check(n in (12,18,24) and m in (3*n//2,(7*n+2)//4,2*n),'unregistered random dimensions')
    with np.load(path,allow_pickle=False) as z:
        A,b,P=(z[k] for k in ('A','b','known'))
        ids=z['family_id' if 'family_id'in z.files else ('ids' if 'ids'in z.files else 'groups')]
    Q=len(ids);V=len(pspec['views'])
    check(len(set(ids))==Q and A.shape==(Q,m,w) and (A.sum(2)==3).all() and (A.astype(bool).any(1).sum(1)==n).all()
       and A.dtype==np.uint8 and b.dtype==np.uint8 and P.dtype==np.int8
       and np.isin(b,[0,1]).all() and np.isin(P,[-1,0,1]).all(),'unexpected numerical input shape or values')
    if b.shape==(Q,m) and pspec['kind']=='random':b=np.broadcast_to(b[:,None],(Q,V,m))
    if P.shape==(Q,w) and pspec['kind']=='chain':P=np.broadcast_to(P[:,None],(Q,V,w))
    check(b.shape==(Q,V,m) and P.shape==(Q,V,w),'physical view counts')
    check((P[~np.broadcast_to(A.astype(bool).any(1)[:,None],P.shape)]==0).all(),'inactive widths must be inert')
    return A,b,P,ids

def master(seed,h,j,like,W):
    check(W in (81,129),'opening width outside benchmark')
    return v.opening(seed,h,j,like,129)[:,:W].contiguous()

def frozen_emit(model,a,s,m,A,b,P,alpha,caps=CAPS):
    W=A.shape[-1]; Q=len(A); V=b.shape[1]; raw=[]; clocks=[]; direct=[]
    kwargs=dict(batch=8,mult=None if a=='strm' else alpha/f.t.alpha(a,'reach'))
    # Same canonical Gaussian master path for both ambient widths, and for all paired views.
    cb={'opening':master}
    with patch.dict(g.infer.__globals__,cb):
      for vi in range(V):
        d=dict(A=A,b=b[:,vi:vi+1],known=P[:,vi])
        out,bitclock=g.infer(model,a,d,s,m,caps,**kwargs)
        check(out.shape==(Q,1,len(caps),W) and (out>=0).all() and (out<=1).all()
              and ((P[:,vi,None,:]<0)|(out[:,0]==P[:,vi,None,:])).all()
              and bitclock['microsteps']==max(caps) and bitclock['n_chains']==1,'not a literal one-chain emission')
        check(bitclock['physical_module_calls']==((Q+7)//8)*max(caps),'real physical call count mismatch')
        kk=caps[max(0,len(caps)-3)]; d0={k:z[:8]for k,z in d.items()}
        y0,timing0=g.infer(model,a,d0,s,m,(kk,),direct=True,**kwargs)
        check(np.array_equal(out[:8,0,caps.index(kk)],y0[:,0,0]),'same start fixed-K endpoint vs preserved prefix diverged')
        direct.append(dict(K=kk,boards=len(y0),physical_calls=timing0['physical_module_calls']))
        raw.append(out[:,0]);clocks.append(bitclock)
    if a!='strm':
        check(all(x['start_sha']==clocks[0]['start_sha']for x in clocks),'start bytes differ in two paired physical views')
    return np.stack(raw,axis=1),clocks,direct

def run(opt):
    sel,h=opt.selection.resolve(),opt.held_registration.resolve()
    check(sel.is_relative_to(R) and h.is_relative_to(R),'selection/held registry must stay private')
    ps,code,stage=authority(sel,h,opt.panel,opt.fit,opt.selection_sha)
    data_file=verify(ps['inputs'])
    out=f.OUT/'held-physical'/opt.fit/opt.panel
    check(out.is_relative_to(f.OUT/'held-physical') and all(x.isidentifier() or x.replace('-','_').replace('.','_').isidentifier()
          for x in (opt.fit,opt.panel)),'invalid custodian path identifiers')
    check(not (f.OUT/'PAUSE').exists(),'scoped numerical hold paused')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'owner.lease').open('a')as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rawfile=out/'returns.npz'; receipt=out/'native.json'
        check(not rawfile.exists() and not receipt.exists(),'do not overwrite existing held bytes')
        model,mf,weight,dose=g.load(stage); a,s=mf['actor'],mf['seed'];  alpha=code['alpha']
        A,b,P,ids=input_only(data_file,ps); Q=len(ids); V=b.shape[1]
        z,clocks,direct=frozen_emit(model,a,s,ps['m_actual'],A,b,P,alpha)
        savez(rawfile,words=z,K=np.asarray(CAPS),groups=ids)
        put(receipt,dict(fit_id=opt.fit,panel_id=opt.panel,raw_sha=sha(rawfile),captured_K=CAPS,max_inner_step=max(CAPS),
                         starts_per_board_view=1,reset_count=0,one_continuous_state=True,oracle_used_for_output=False,
                         board_inner_steps=Q*V*max(CAPS),batch_module_calls=sum(q['physical_module_calls']for q in clocks),
                         tie_policy='argmax_first',pinned_output='copy_public_pins_after_readout',
                         operator=a+' exact archived operator and explicit shape glue, private R25 scratch only',
                         timing=dict(clock_scope='observed_whole_max_K_trace',process_cpu_s=sum(c['cpu_s']for c in clocks),
                                     elapsed_wall_s=sum(c['wall_s']for c in clocks)),
                         paired_master_gaussian_N=129,direct_prefix_checks=direct,body=clocks,alpha=alpha,
                         dtype='FP32',train_dose=dose,weight_sha=weight,selector_sha=sha(sel),held_registration_sha=sha(h),
                         panel_data_sha=sha(data_file),id_sha=hashlib.sha256(ids.tobytes()).hexdigest()))
        print('HELD raw only',opt.fit,opt.panel,sha(receipt),flush=True)

def unit():
    d=f.dummy()[36]; A=d['A'][:8]; R=d['b'][:8]; P=d['known'][:8]; b=np.stack((R,R,R),axis=1)
    for a in ('strm','attention','pairs'):
        model,_=f.fresh(a,71,f.recipe(a,'1.0','anchored',8))
        z,clocks,tests=frozen_emit(model,a,71,36,A,b,P,{'strm':0,'attention':64,'pairs':48}[a],caps=(1,2,4,8))
        check(z.shape==(8,3,4,81) and len(tests)==3 and all(c['recorded_output_ties']>=0 for c in clocks),'incorrect physical unit lane')
        print('synthetic no-held model output exact parser',a,z.shape,[c['physical_module_calls']for c in clocks],flush=True)

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('mode',choices=('unit','held'))
    q.add_argument('--selection',type=Path);q.add_argument('--held-registration',type=Path);q.add_argument('--panel');q.add_argument('--fit')
    q.add_argument('--selection-sha')
    a=q.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with patch.object(f.t.net,'unpack',f.t.unpack),patch.object(f.t.net.RawRows,'bind',f.t.bind):
        if a.mode=='unit':unit()
        else:
            check(all((a.selection,a.held_registration,a.panel,a.fit,a.selection_sha)),'no implicit held option')
            run(a)
if __name__=='__main__':main()
