"""L19 dev prelock, fixed native timers, one closed fresh bank, parallel actor returns."""
import argparse,fcntl,itertools,math,os,statistics,sys,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import l19_data as d
import l19_fit as f
import l19_infer as g
import train as t
from bench_bank import check,read,sha,put,savez
OUT=d.OUT; HERE=d.HERE; ROOT=d.ROOT
SEEDS=f.SEEDS;MODELS=f.MODELS;DV=(11,29)
DEV_H=d.DEV;MAIN_K=d.BASE_K
def tag(a,h,s):
    return f'{a}-T{h}-s{s}'
def noheld():
    check(not (OUT/'selection.json').exists() and not list((OUT/'data').glob('held-*.npz')),
          'held or release already exists; selector cannot replay after final access')
def fit_menu():
    rows={}
    tape={}
    for a,h,s in itertools.product(MODELS,d.TRAIN,SEEDS):
        w,r=f.verified(a,h,s,384);p=w.parent/'complete.json'; x=r['manifest'];k=x['shared_tape']
        info=r['history'][-1]
        check((x['family'],x['Htrain'],x['seed'],x['ambient'],x['step_count'],x['batch'],x['differentiated_last'])==
              (a,h,s,d.N,384,8,8),'fit lineage/settings')
        check(tape.setdefault(s,k)==k and info['presented_formula_draws']==3072 and info['free_positions']==3072*h,
              'unequal shared schedule or wrong pure exposure')
        check(x['source_hashes']==f.sources() and x['preheld_data_seal']==sha(OUT/'data/registration.json'),
              'stale source/current role')
        rows[tag(a,h,s)]=dict(receipt=str(p.relative_to(OUT)),sha=sha(p),weights=str(w.relative_to(OUT)),
                              weights_sha=sha(w),summary=info,training_tape=k)
    return rows
def dev_score(a,T,s):
    check(s in DV,'reserved replicate cannot tune representative length')
    noheld(); p=OUT/'dev-numeric'/tag(a,T,s);p.mkdir(parents=True,exist_ok=True)
    file=p/'complete.json'
    if file.exists():
        r=read(file)
        check(r['source']==sha(Path(__file__)),'different dev source; cannot silently substitute')
        check(all(sha(p/f'H{h}.npz')==v['raw_sha']for h,v in r['each_H'].items()),'dev raw changed')
        return
    m,weights,_=f.load(a,T,s,384); values={}
    with (p/'lease').open('a')as own:
      fcntl.flock(own.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
      for h in DEV_H:
        x=d.load('dev',h)
        z,c=g.infer(m,a,g.inputs(x),s,h,(2*h,))
        hit=g.score(x,z); fn=p/f'H{h}.npz'
        if fn.is_file(): 
            with np.load(fn,allow_pickle=False) as t0:check(np.array_equal(z,t0['bits'])and np.array_equal(x['ids'],t0['ids'])and tuple(t0['caps'])==(2*h,),'old dev raw changed')
        else:savez(fn,bits=z,ids=x['ids'],caps=np.asarray((2*h,)))
        values[str(h)]=hit|dict(raw_sha=sha(fn),clock=c)
      put(file,dict(family=a,Htrain=T,seed=s,checkpoint_sha=weights,each_H=values,source=sha(Path(__file__)),
                    train_role_untouched=True,preheld_data_seal=sha(OUT/'data/registration.json'),phys_preceded_held=True))
    print('dev exact current literal',tag(a,T,s),sha(file),{h:p['both_full'][0]for h,p in values.items()},flush=True)
def representative(rows):
    by={}
    dev={}
    for a,z,s in itertools.product(MODELS,d.TRAIN,DV):
        who=tag(a,z,s); p=OUT/'dev-numeric'/who/'complete.json'
        a0=read(p)
        check(a0['checkpoint_sha']==rows[who]['weights_sha'] and a0['source']==sha(Path(__file__)),'dev source candidate mismatch')
        check(all(sha(p.parent/f'H{h}.npz')==z0['raw_sha']for h,z0 in a0['each_H'].items()),'dev receipts differ')
        dev[who]=dict(sha=sha(p),rel=str(p.relative_to(OUT)))
        by[a,z,s]=a0['each_H']
    n=d.PLANS['dev'][1]*len(DV)
    pooled={h:{f'{a}-T{z}':sum(by[a,z,s][str(h)]['both_full'][0]for s in DV) for a,z in itertools.product(MODELS,d.TRAIN)}for h in DEV_H}
    # Who has enough dynamic range? Never switch from whole to the easier far measure afterward.
    keys={h:(sum(.1*n<=v<=.9*n for v in rows0.values()),-sum(abs(v-n/2) for v in rows0.values()),-h)
          for h,rows0 in pooled.items()}
    hk=max(keys,key=keys.get)
    return dict(H=hk,threshold_count=keys[hk][0],adequate=keys[hk][0]>0,
                criterion='K=2*Htest whole-pair range 10..90 percent, pooled fixed development seeds 11 and 29; tie closer to 50% then lower H',
                DEV_subject_count_per_method_and_train_length=n,named_geometries_per_length=n//len(DV),
                pooled_correct_counts=pooled,fit_receipts=dev)
def direct_clocks(Hlist,tagname):
    ep=384
    m={a:f.load(a,12,29,ep)for a in MODELS}
    policy={}
    rng=np.random.default_rng(1162755)
    for h in Hlist:
        cases=d.tiny(h,8,46112+h,set())
        jobs=[(a,b,k)for a in MODELS for b in (8,)for k in sorted({8,16,32,64,128,2*h})]
        if h in (24,):
            jobs += [(a,1,k) for a in MODELS for k in (64,128)]
        logs={}; two={}
        for a in MODELS:
            actor=m[a][0]; g.infer(actor,a,g.inputs(cases),29,h,(8,),direct=True)
        for rep in range(2):
            for ix in rng.permutation(len(jobs)):
                a,B,k=jobs[ix];actor,w,_=m[a]
                k0=f'{a}-B{B}-K{k}'
                raw,clock=g.infer(actor,a,g.inputs(cases,8 if B==8 else 2),29,h,(k,),batch=B,direct=True)
                fp=d.b.digest(raw.tobytes())
                check(two.setdefault(k0,fp)==fp and clock['microsteps']==k,'non-repeatable direct measured return')
                logs.setdefault(k0,[]).append(clock|{'output_fp':fp,'weight_sha':w})
        book={}
        for k,r in logs.items():
            n=16 if '-B8-'in k else 4
            book[k]=dict(cpu_ms=statistics.median(c['cpu_s']*1000/n for c in r),
                              wall_ms=statistics.median(c['wall_s']*1000/n for c in r),rep=r)
        cost=book['strm-B8-K64']['cpu_ms']
        match={a:max([cap for m0,B,cap in jobs if m0==a and B==8 and book[f'{a}-B8-K{cap}']['cpu_ms']<=cost],default=None)
               for a in MODELS}
        policy[str(h)]=dict(rows=book,batch8_STRM_K64_cpu_ms=cost,match_at_cap=match)
        print('direct timing charged',h,round(cost,5),match,flush=True)
    p=OUT/f'{tagname}.json'
    put(p,dict(source=sha(Path(__file__)),actual_hardware=sys.platform,rows=policy,seed=29,Htrain=12,
               endpoint_budget_uses_exact_timed_dev_returns=True,known_test_data_never_used=True,reps=2))
    return p
def clock_core():
    noheld()
    direct_clocks((12,24,48,72),'timing-core')
def choose_final():
    noheld()
    rows=fit_menu(); r=representative(rows)
    p=OUT/'timing-core.json'
    if not p.exists(): p=direct_clocks((12,24,48,72),'timing-core')
    proof=read(p)
    check(read(p)['source']==sha(Path(__file__)) and set(proof['rows'])=={'12','24','48','72'},'wrong native timing book')
    timings={p.name:sha(p)};combined=proof['rows'].copy()
    if str(r['H']) not in combined:
        pp=direct_clocks((r['H'],),'timing-representative')
        timings[pp.name]=sha(pp);combined |=read(pp)['rows']
    q=dict(preheld_data_seal=sha(OUT/'data/registration.json'),not_materialized_before_policy=True,
           terminal_receipts=rows,representative=r,timing_shas=timings,
           same_CPU_cap={h:dict(budget_ms=row['batch8_STRM_K64_cpu_ms'],cap=row['match_at_cap'])for h,row in combined.items()},
           fit_budget_same_board_exposure=384,
           equal_positions={'6':384,'12':192,'24':96},monotone_curve_compression_not_a_scaling_law=True,
           main_caps=d.BASE_K,test_exact_twoH=True,
           source_sha=sha(Path(__file__)),infer_sha=sha(Path(g.__file__)),scope='fixed pinned isolated paths only')
    sel=OUT/'selection.json';put(sel,q)
    print('selection exact sealed before held',r['H'],r['threshold_count'],sha(sel),flush=True)

def production_gate():
    sel=OUT/'selection.json';b=read(sel);lock=sha(sel)
    check(b['source_sha']==sha(Path(__file__)) and b['infer_sha']==sha(Path(g.__file__)) and
          b['not_materialized_before_policy'] is True,'postheld source/selection drift')
    check(read(OUT/'data/held-receipt.json')['selector_sha']==lock,'wrong held build receipt')
    return b,lock
def emit(a,T,s):
    b,lock=production_gate();who=tag(a,T,s)
    loc=OUT/'held';loc.mkdir(exist_ok=True)
    with (loc/f'.{who}.lock').open('a')as own:
      fcntl.flock(own.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
      m,fit_sha,_=f.load(a,T,s,384)
      row=b['terminal_receipts'][who]
      check(fit_sha==row['weights_sha'] and sha(OUT/row['receipt'])==row['sha'],'weights not part of locked cohort')
      stamps={}
      for h in d.TEST:
        tag0=f'{who}-H{h}'; desc=loc/f'{tag0}.json';raw=desc.with_suffix('.npz')
        if desc.is_file():
            last=read(desc);check(last['selection_sha']==lock and last['raw_sha']==sha(raw) and last['weights_sha']==fit_sha,'bad old main raw')
        else:
            check(not raw.exists(),'incomplete prior raw output; explicit custody recovery rather than overwrite')
            x=d.load('held',h);c=d.caps(h)
            bits,timebook=g.infer(m,a,g.inputs(x),s,h,c)
            savez(raw,bits=bits,ids=x['ids'],caps=np.asarray(c))
            put(desc,dict(raw_sha=sha(raw),weights_sha=fit_sha,selection_sha=lock,method=a,Htrain=T,seed=s,H=h,K=c,
                          clock=timebook,one_start_no_analytic_check=True))
            print('raw leaf',who,h,round(timebook['cpu_s'],3),sha(raw),flush=True)
        stamps[desc.name]=sha(desc)
      d0=loc/f'done-{who}.json';r=dict(selection_sha=lock,actors=stamps)
      if d0.exists():check(read(d0)==r,'terminal raw stamp drift')
      else:put(d0,r)
      print('main native actor complete',who,sha(d0),flush=True)
def read_main(a,T,s,h,seal,q,K):
    f0=OUT/'held'/f'{tag(a,T,s)}-H{h}.npz'; rec=read(f0.with_suffix('.json'))
    check(rec['selection_sha']==seal and sha(f0)==rec['raw_sha'],'wrong companion original')
    with np.load(f0,allow_pickle=False)as z:
        bits=z['bits'][:q,:,[list(z['caps']).index(k)for k in K],:];ids=z['ids'][:q].copy()
    return bits,ids,rec
def companion(a,T,s):
    b,lock=production_gate();who=tag(a,T,s); p=OUT/'companion'/who;p.mkdir(parents=True,exist_ok=True)
    with (p/'companion.lock').open('a')as own:
      fcntl.flock(own.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
      ep=b['equal_positions'][str(T)];fit,weights,r=f.load(a,T,s,ep)
      check(r['free_positions']==18432,'matched unique-free-position exposure budged')
      note={}
      for H in d.EXPOSURE_H:
        o=p/f'positions-H{H}.json'; q=24;caps=tuple(sorted({64,128,2*H}))
        if o.exists():
            before=read(o);check(before['selector']==lock,'companion lock mismatch');note[o.name]=sha(o);continue
        z0=d.load('held',H);x={k:v[:q]for k,v in z0.items()};dt=None
        if ep==384:
            z,ids,rec=read_main(a,T,s,H,lock,q,caps)
            check(np.array_equal(ids,x['ids']) and rec['weights_sha']==weights,'nonidentity reuse')
            path=OUT/'held'/f'{who}-H{H}.npz'
        else:
            z,dt=g.infer(fit,a,g.inputs(x),s,H,caps)
            path=o.with_suffix('.npz');savez(path,bits=z,ids=x['ids'],caps=np.asarray(caps))
        put(o,dict(selector=lock,weights=weights,scope='matched free-position exposures, not Adam steps/example count',
                   epoch=ep,free_positions=18432,H=H,caps=caps,metrics=g.score(x,z),clock=dt,
                   reused=ep==384,raw=dict(relative=str(path.relative_to(OUT)),sha=sha(path))))
        note[o.name]=sha(o)
      if s==29:
        full,w,_=f.load(a,T,s,384)
        for H in d.COMPACT_H:
            o=p/f'compact-H{H}.json';q=16
            if o.exists():check(read(o)['selector']==lock,'compact lock mismatch');note[o.name]=sha(o);continue
            z0=d.load('held',H);x={k:v[:q]for k,v in z0.items()}
            same,ids,rec=read_main(a,T,s,H,lock,q,(128,))
            check(np.array_equal(ids,x['ids'])and rec['weights_sha']==w,'compact proof source mismatch')
            wide,ct0=g.infer(full,a,g.inputs(x),s,H,(128,),direct=True)
            small,ct1=g.infer(full,a,g.inputs(x),s,H,(128,),direct=True,compact=True)
            check(np.array_equal(wide,same)and ct0['start_sha']==ct1['start_sha'],'width control changed same-start checkpoint/readout')
            z=o.with_suffix('.npz');savez(z,wide=wide,compact=small,ids=ids,caps=np.asarray((128,)))
            put(o,dict(selector=lock,H=H,weights=w,same_active_Gaussian_width_removal=True,raw_sha=sha(z),
                       wide_metrics=g.score(x,wide),compact_metrics=g.score(x,small),
                       wide_clock=ct0,compact_clock=ct1))
            note[o.name]=sha(o)
      # Also append actual independent subset identity and seal side panels.
      end=p/'complete.json';out=dict(selection_sha=lock,main=sha(OUT/'held'/f'done-{who}.json'),report=note)
      if end.exists():check(read(end)==out,'side panels terminal stamp drift')
      else:put(end,out)
      print('matched witness/exposure/width companion',who,sha(end),flush=True)
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('stage',choices=('dev','clock','select','make-held','raw','companion','raw-only'))
    arg.add_argument('--actor',choices=MODELS);arg.add_argument('--train-h',type=int,choices=d.TRAIN)
    arg.add_argument('--seed',type=int,choices=SEEDS)
    v=arg.parse_args();torch.set_num_threads(1)
    if v.stage in ('dev','raw','companion','raw-only'):
        check(v.actor is not None and v.train_h in d.TRAIN and v.seed in SEEDS,'ambiguous actor identity')
    with patch.object(t.net,'unpack',t.unpack),patch.object(t.net.RawRows,'bind',t.bind):
        if v.stage=='dev':dev_score(v.actor,v.train_h,v.seed)
        elif v.stage=='clock':clock_core()
        elif v.stage=='select':choose_final()
        elif v.stage=='make-held':d.one_role('held')
        else:
            if v.stage!='companion':emit(v.actor,v.train_h,v.seed)
            if v.stage!='raw-only':companion(v.actor,v.train_h,v.seed)
if __name__=='__main__':main()
