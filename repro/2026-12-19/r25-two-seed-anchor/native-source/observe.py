"""Out-of-band same-checkpoint TRAIN and DEV SR with exact exposure counts; no held."""
import argparse,fcntl,hashlib,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import fit_native as f
import grade_dev as g
from bench_bank import check,read,sha,put,savez
CAPS=(8,16,24,28,32,36,48,64,96,128)
V=("none","one-third","two-thirds")

def exposure(bank,n,kind,seed,dose,draw_hash):
    ds,ds_sha=f.draw(seed,n,kind,bank)
    check(ds_sha==draw_hash and 0<dose<=len(ds),'TRAIN exposure ledger does not match weights')
    seen={m:np.zeros((len(bank[m]['A']),3),np.int32)for m in f.SHAPES[n]}
    for m,ix,v,_,_ in ds[:dose]:np.add.at(seen[m],(ix,v),1)
    check(sum(v.sum()for v in seen.values())==dose*f.B,'actual sample count mismatch')
    return seen

def fixed_train(ids,m,size):
    return np.asarray(sorted(range(len(ids)),key=lambda i:hashlib.sha256(b'R25-train-held-apart-monitor-v1:'+str(m).encode()+b':'+bytes(ids[i])).digest())[:size])

def trace(model,a,n,s,q,m,z,alpha,role,tape_seen):
    A,b,P,ids,y=[z[k]for k in ('A','b','known','ids','truth')]
    check(A.shape==(q,m,f.N) and b.shape==(q,m) and P.shape==(q,3,f.N),'observer wrong panel schema')
    report={};out={}
    start=None
    for v,label in enumerate(V):
        known=P[:,v]
        bits,h=g.infer(model,a,dict(A=A,b=b[:,None],known=known),s,m,CAPS,batch=8,
                       mult=(None if a=='strm'else alpha/f.t.alpha(a,'reach')))
        check(bits.shape==(q,1,len(CAPS),f.N) and bits.dtype==np.uint8 and h['microsteps']==max(CAPS)
              and h['n_chains']==1 and ((known[:,None,None]<0)|(bits==known[:,None,None])).all()
              and np.isin(bits,[0,1]).all(),'checked measurement must be an actual single trajectory')
        if start is None:start=h['start_sha']
        else:check(start==h['start_sha'],'observation views changed start bytes')
        x=bits[:,0]; clauses=((x.astype(np.int16)@A.astype(np.int16).transpose(0,2,1))&1)==b[:,None,:]
        whole=clauses.all(2)
        check(np.array_equal(whole,(x==y[:,None]).all(-1)),'literal witness grade and unique fixed target differ')
        free=known<0
        correct=(x==y[:,None])&free[:,None]
        exposure_counts={}
        if role=='train':
            check(tape_seen.shape==(q,3),'source train exposure mask shape')
            physical=tape_seen.sum(1)
            for name,mask in (('named_seen_any_view',physical>0),('exact_input_seen',tape_seen[:,v]>0),
                              ('named_never_seen',physical==0),('exact_input_unseen',tape_seen[:,v]==0)):
                exposure_counts[name]=dict(geometries=int(mask.sum()),exact=whole[mask].sum(0).tolist(),
                     satisfied_clauses=clauses[mask].sum((0,2)).tolist(),free_bits_hit=correct[mask].sum((0,2)).tolist(),
                     free_bits_total=int(free[mask].sum()))
            exposure_counts['sum_exact_view_draws']=int(tape_seen[:,v].sum())
        d=dict(geometries=q,physical_train_count=m,whole=whole.sum(0).tolist(),
           clauses_hit=clauses.sum((0,2)).tolist(),clauses_total=q*m,free_bits_hit=correct.sum((0,2)).tolist(),
           free_bits_total=int(free.sum()),depends_on_recorded_exposure=exposure_counts,native_clock=h,
           last_to_next_lost=(whole[:,:-1]&~whole[:,1:]).sum(0).tolist(),
           last_to_next_gained=(~whole[:,:-1]&whole[:,1:]).sum(0).tolist())
        report[label]=d
        out[f'{label}-packed_boards']=np.packbits(x,axis=-1,bitorder='little')
        out[f'{label}-sample_clause_counts']=clauses.sum(2).astype(np.uint8)
        out[f'{label}-sample_free_counts']=correct.sum(2).astype(np.uint8)
        out[f'{label}-exact']=whole
    out['ids']=ids;out['caps']=np.asarray(CAPS)
    return report,out

def observe(stage,dp,size,roles):
    model,mf,weight,dose=g.load(stage)
    bank,registration=f.data(dp,mf['n'])
    check(registration==mf['data_sha'],'monitor accidentally saw different training bank')
    n,a,s,kind=[mf[k]for k in ('n','actor','seed','tape')]
    tape=exposure(bank,n,kind,s,dose,mf['tape_sha'])
    alpha={'strm':0,'attention':64,'pairs':48}[a]
    out=f.OUT/'metric-observers'/stage.parent.name/f'i{dose}'
    out.mkdir(exist_ok=True,parents=True)
    with (out/('observe-fixed-'+str(size)+'.lease')).open('a')as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for role in roles:
            dest=out/(role+f'-fixed-{size}.json');raw=dest.with_suffix('.npz')
            if dest.exists():
                j=read(dest)
                check(j['weight_sha']==weight and j['raw_sha']==sha(raw) and j['registration']==registration,
                      'attempt to reuse different observer result')
                print('exact existing SR reused',sha(dest),flush=True);continue
            summary={}; values={}
            for m in f.SHAPES[n]:
                seen=None
                if role=='train':
                    idx=fixed_train(bank[m]['ids'],m,size)
                    q={k:z[idx]for k,z in bank[m].items()}
                    seen=tape[m][idx]
                else:q,_=g.contents(dp,n,m,size)
                row,x=trace(model,a,n,s,size,m,q,alpha,role,seen)
                summary[str(m)]=row
                for k,v in x.items():values[f'm{m}--{k}']=v
            savez(raw,**values)
            sig=read(stage)
            put(dest,dict(role=role,n=n,method=a,seed=s,recipe=mf['recipe'],data_output_only_after_prediction=True,
                           held_opened=False,trained_formula_draws=dose*f.B,opt_steps=dose,weight_sha=weight,
                           native_stage_sha=sha(stage),registration=registration,shape_stage_manifest_sha=mf['tape_sha'],
                           optimizer_clock_counts=sig['last_update'],first_optimizer_call=sig['first_update'],
                           readout=f'one fixed FP32 trajectory per view; anchor copied from given only; {size} named geometries per m',
                           alpha=alpha,K=CAPS,cells=summary,raw_sha=sha(raw)))
            print('recorded exact '+role+' SR',dest,sha(dest),flush=True)

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('--stage',type=Path,required=True);q.add_argument('--data',type=Path,required=True)
    q.add_argument('--roles',nargs='+',choices=('train','dev'),default=('train','dev'))
    q.add_argument('--size',type=int,choices=(32,48,96),default=48)
    o=q.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with patch.object(f.t.net,'unpack',f.t.unpack),patch.object(f.t.net.RawRows,'bind',f.t.bind):
        observe(o.stage.resolve(),o.data.resolve(),o.size,tuple(dict.fromkeys(o.roles)))
if __name__=='__main__':main()
