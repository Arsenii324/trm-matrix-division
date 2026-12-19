"""F38 sealed confirmation; reuse identical DEV forecast operator, evaluate both held queries."""
from pathlib import Path
import fcntl,hashlib,time
import numpy as np
from conditional_horizon_F38_qualification import T,storage,need
from conditional_horizon_F38_fit import ROOT,SEEDS,ARMS,STOP,D,resource
from conditional_horizon_F38_dev import infer,shared_start,source,CAP,choose
from conditional_horizon_F38_held_inputs import OUT,PROTO,verify,gate
P=OUT/'observations'
ACTUAL='57b982f5eca04a467682e03da4129ca55a8040f4d6951ba1e5bbf1a83caa8a02'
KPI=('full','endpoint','oracle_full','minE_full','postSET_suffix','at_SET','next_at_SET')
TASK=('RESET','PARITY')

def vector(raw,data):
    y=data['y']; c=data['cells'];n=len(c);ii=np.arange(n)
    boards=np.stack([raw[f'boards_{v}'] for v in CAP]);e=np.stack([raw[f'energy_{v}'] for v in CAP])
    need(boards.shape[1:]==y.shape and np.isfinite(e).all(),'lost physical tape or finite score')
    loc=np.arange(y.shape[-1])[None,None,None,:]; plan={}
    for col,name in ((1,'early'),(2,'late')):
        q=c[:,col]; window=(loc<=q[:,None,None,None])&(loc>0)
        need(((boards[:,:,0]==boards[:,:,3])|~window[:,0][None]).all(),'future-only held causal decoded invariance failed with common initializer')
        if col==1:
            need(((boards[:,:,0]==boards[:,:,2])|~window[:,0][None]).all(),'late relevant edit touched earlier causally held prefix')
        err=(boards==y)|~window[None]; full=err.all(-1);core={}
        at=q-c[:,3]; cutoff=at.clip(1,y.shape[-1]-2)
        for j,k in enumerate(CAP):
            pred=boards[j]; sel=e[:j+1].argmin(0)
            end=(pred[ii,:,:,q]==y[ii,:,:,q]); elected=np.take_along_axis(full[:j+1],sel[None],axis=0)[0]
            rr=((pred==y)|~(window&(loc>=at[:,None,None,None]))).all(-1)
            cur=pred[ii,:,:,cutoff]==y[ii,:,:,cutoff]; after=pred[ii,:,:,cutoff+1]==y[ii,:,:,cutoff+1]
            rr[c[:,0]!=0]=False;cur[c[:,0]!=0]=False;after[c[:,0]!=0]=False
            core[str(k)]=np.stack((full[j],end,full[:j+1].any(0),elected,rr,cur,after),axis=-1).astype(np.int16)
        plan[name]=core
    return plan

def scalar(raw,d):
    y=d['y'].tolist();cl=d['cells'].tolist()
    a=[raw[f'boards_{j}'].tolist() for j in CAP]; energy=[raw[f'energy_{j}'].tolist() for j in CAP]
    answer={}
    for name,p in (('early',1),('late',2)):
        by={str(k):[] for k in CAP}
        for i,row in enumerate(cl):
            q=row[p]; is_reset=row[0]==0; r=q-row[3]
            groups=[[] for _ in CAP]
            for v in range(4):
                variants=[[] for _ in CAP]
                for b in range(2):
                    t=y[i][v][b]
                    hits=[n[i][v][b][1:q+1]==t[1:q+1] for n in a]
                    for j,k in enumerate(CAP):
                        w=min(range(j+1),key=lambda q0:(energy[q0][i][v][b],q0)); fn=a[j][i][v][b]
                        variants[j].append((hits[j],fn[q]==t[q],any(hits[:j+1]),hits[w],
                           is_reset and fn[r:q+1]==t[r:q+1],
                           is_reset and fn[r]==t[r], is_reset and fn[r+1]==t[r+1]))
                for j,k in enumerate(CAP):groups[j].append(variants[j])
            for j,k in enumerate(CAP): by[str(k)].append(groups[j])
        answer[name]={k:np.asarray(v,np.int16) for k,v in by.items()}
    return answer

def detail(z,d):
    c=d['cells'];out={}
    cells=sorted(set(map(tuple,c[:,:6])))
    for name,pos in (('early',1),('late',2)):
        out[name]={}
        for k,r in z[name].items():
            items={}
            for s in cells:
                g=(c[:,:6]==s).all(1);m=r[g]
                tag,h0,h1,age,den,par=map(int,s)
                items[f'{TASK[tag]}:{h0}:{h1}:{age}:{den}:{par}']=dict(base_families=int(g.sum()),
                   total_variants=int(g.sum())*8,all_variant_counts=dict(zip(KPI,map(int,m.sum((0,1,2))),strict=True)),
                   reference_counts=dict(zip(KPI,map(int,m[:,0].sum((0,1))),strict=True)))
            out[name][k]=items
    return out

def mass_out(a,c):
    res={}
    for name,pos in (('early',1),('late',2)):
        h=a[name]
        for k,v in h.items():
            for task in (0,1):
                for q in sorted(set(c[:,pos])):
                    j=(c[:,0]==task)&(c[:,pos]==q); x=v[j]
                    suffix=':'.join((name,k,TASK[task],str(q)))
                    res[suffix]=dict(families=int(j.sum()),variants=int(j.sum())*8,
                         all_counts={n:int(x[...,i].sum()) for i,n in enumerate(KPI)},
                         age_2_reference=dict(zip(KPI,map(int,v[j&(c[:,3]==2),0].sum((0,1))),strict=True)) if not task else None,
                         both_start_both_future_robust=int(x[:,[0,3],:,0].all((1,2)).sum()))
    return res

def output_contrasts(a,raw,d):
    pos=d['cells']; y=d['y'];n=len(pos)
    out={}
    for t,col in (('early',1),('late',2)):
        q=pos[:,col]
        for k in CAP:
            b=raw[f'boards_{k}'];pred=b[np.arange(n),:,:,q];truth=y[np.arange(n),:,:,q];
            selfeq=a[t][str(k)];row={}
            for q0 in sorted(set(q)):
                for kind in (0,1):
                    i=(q==q0)&(pos[:,0]==kind); v=pred[i]; truth_i=truth[i]
                    other=(1 if t=='early' else 2)
                    assert ((truth_i[:,0]!=truth_i[:,other])).all()
                    row[f'{TASK[kind]}:{int(q0)}']=dict(families=int(i.sum()),pairs_both_initial=int(2*i.sum()),
                        expected_flip_observed=int((v[:,0]!=v[:,other]).sum()),
                        expected_flip_both_correct=int(((v[:,0]==truth_i[:,0])&(v[:,other]==truth_i[:,other])).sum()),
                        after_both_native_final_bit_flip=int((v[:,0]!=v[:,3]).sum()),total_correct_paths=int(selfeq[i,...,0].sum()))
            out[f'{t}:{k}']=row
    return out

def compare(all_arrays, data, metric_index):
    c=data['cells'];ans={}
    for seed,arms in all_arrays.items():
        out={}
        for name,ccol in (('early',1),('late',2)):
            for k in CAP:
                for t in (0,1):
                    for q in sorted(set(c[:,ccol])):
                        idx=(c[:,0]==t)&(c[:,ccol]==q)
                        n=int(idx.sum())
                        outname=f'{name}:{k}:{TASK[t]}:{int(q)}'
                        rr={};grid=c[idx,:6]
                        for ar0,ar1 in ((1,0),(2,0),(2,1)):
                            L,R=ARMS[ar0],ARMS[ar1]
                            dif=(arms[L][name][str(k)][idx][...,metric_index]-arms[R][name][str(k)][idx][...,metric_index]).mean((1,2))
                            boot=np.zeros((4096,len(metric_index)),float)
                            r=np.random.default_rng(20261219095057+seed*1000+int(q)*13+k)
                            for group in sorted(set(map(tuple,grid))):
                                cl=np.flatnonzero((grid==group).all(1))
                                pick=r.choice(cl,size=(4096,len(cl)),replace=True)
                                boot+=dif[pick].sum(1)
                            rr[L+' minus '+R]=dict(pp=(100*dif.mean(0)).tolist(),CI95_by_families=(100*np.quantile(boot/n,[.025,.975],axis=0)).tolist())
                        out[outname]=rr
        ans[str(seed)]=out
    return ans

def main():
    T.set_num_threads(1); host=resource(True)
    inp=OUT/'input-only.json';f=OUT/'inputs.npz'; q=storage.read(inp)
    need(storage.sha(inp)==ACTUAL and storage.sha(f)==q['exact_raw'] and storage.sha(PROTO)==q['protocol'] and q['gate']==gate(),
         'fresh independently checked input or registered gate changed')
    ft=ROOT/'complete.json';kk=storage.read(ft);need(kk['actual_fits']==6,'incomplete matched train')
    with np.load(f,allow_pickle=False) as t:data=dict(t)
    verify(data);x=T.from_numpy(data['x'].astype(np.int64));n=len(x);x=x.reshape(n*4,2,65)
    a=P/'plan.json';end=P/'complete.json';check=P/'independent-cold-proof.json'
    P.mkdir(mode=0o700,parents=True,exist_ok=True)
    spec=dict(frozen_data=storage.sha(f),bank_meta=storage.sha(inp),gate=storage.sha(PROTO),
       fits=storage.sha(ft),writer=storage.sha(Path(__file__)),paired_arch_forecast_code=storage.sha(Path(__file__).with_name('conditional_horizon_F38_dev.py')),
       equal_actual_updates=STOP, held_input_families=n,caps=list(CAP),weight_read_selection='everything original terminal',one_exact_initializer_per_family=True,no_final_age_choice=True)
    with (P/'serial.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);need(not check.exists(),'confirmation already sealed, no duplicate')
        if a.exists():need(storage.read(a)==spec,'fresh plan changed')
        else:storage.put(a,spec)
        allproof={}; full={}
        for seed in SEEDS:
            e,_,_=choose(seed); need(storage.sha(ROOT/f's{seed}/complete.json')==kk['seeds'][str(seed)],'child native fit drift')
            net,_=source(seed,ARMS[0],STOP,e);init=shared_start(net,n,seed).repeat_interleave(4,dim=0);zz={};full[seed]={}
            for arm in ARMS:
                m,w=source(seed,arm,STOP,e);p=P/f'{seed}-{arm}.json';raw=p.with_suffix('.npz')
                if not p.exists():
                    if raw.exists():raise RuntimeError('unsealed previous raw state; preserve original, verify before next run')
                    simple,clock=infer(m,x,init); b={}
                    for key,v in simple.items():
                        b[key]=v.reshape(n,4,2,65) if key.startswith('boards_') else v.reshape(n,4,2)
                    gv=vector(b,data);g=detail(gv,data)
                    storage.write_np(raw,b)
                    storage.put(p,dict(weights=w,plan=storage.sha(a),raw=storage.sha(raw),clock=clock,model=arm,seed=seed,
                                  score_details=g,stable_summary=mass_out(gv,data['cells']),counterfactual_forecast=output_contrasts(gv,b,data)))
                rec=storage.read(p);need(rec['weights']==w and rec['raw']==storage.sha(raw) and rec['plan']==storage.sha(a),'changed terminal treatment')
                zz[arm]=storage.sha(p);resource(False);print('F38 held physical arm committed',seed,arm,flush=True)
            sf=P/f'seed-{seed}.json';storage.put(sf,zz);allproof[str(seed)]=storage.sha(sf)
        storage.put(end,dict(plan=storage.sha(a),all_native_returns=allproof,host=host,no_fixture_reuse=True,no_new_fit=True))
        first={};second={}
        for s in SEEDS:
            f0=P/f'seed-{s}.json';assert storage.sha(f0)==allproof[str(s)]
            v0=storage.read(f0); first[s]={};second[str(s)]={}
            for m in ARMS:
                p0=P/f'{s}-{m}.json';r=storage.read(p0);vv=p0.with_suffix('.npz')
                need(storage.sha(p0)==v0[m] and storage.sha(vv)==r['raw'],'independent raw file provenance lost')
                with np.load(vv,allow_pickle=False) as t:raw=dict(t)
                z=scalar(raw,data); need(detail(z,data)==r['score_details'] and mass_out(z,data['cells'])==r['stable_summary'],'independent held numerical count differs')
                first[s][m]=z
                second[str(s)][m]=dict(summary=r['stable_summary'],special=r['counterfactual_forecast'],weights=r['weights'],clock=r['clock'])
        cc=compare(first,data,[0,1,2,3,4])
        storage.put(check,dict(all_archived_counts_equal_independent_scalar=True,full_input_grade_before_results=True,
                    locked=storage.sha(a),terminal=storage.sha(end),n_base_families=n,exact_bootstrap_metric_order=list(KPI[:5]),
                    held_frequency=second,paired_effects_by_task_position=cc))
        print('exact cold F38 held confirmation',storage.sha(check),check,flush=True)

if __name__=='__main__':main()
