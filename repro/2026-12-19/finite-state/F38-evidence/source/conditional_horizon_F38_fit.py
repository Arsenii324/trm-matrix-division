"""F38 matched finite state trainer: input, compute and label mass locked.
One Mac CPU, paired masks only, exact +80 checkpointing; never reads DEV/held data.
"""
from pathlib import Path
import argparse,fcntl,itertools,hashlib,copy,json,os,sys,time
import numpy as np
from conditional_horizon_F38_qualification import active, prepare, source_batch, labels, initial, storage,T,need,OUT,D,W,K,MODES,OLD,query
ROOT=D/'paired-fits'
SEEDS=(29,53); H0=2560; STOP=640; BLOCK=80; MARK=(160,320,480,640)
ARMS=tuple(MODES); ORDER=tuple(itertools.permutations(ARMS)); BATCH=24
PYTHONDONTWRITE=True
trusted='132a143f6b9f2c7354ba6352ea1c6138e2f86d06d67fe580d57af8d052a64de3'
blueprint=Path(__file__).resolve().parents[2]/'research/finite-F38-horizon-training-exposure-prelock.md'
def dig_bytes(x):return hashlib.sha256(x).hexdigest()

def resource(cpu):
    need(not any(p.exists() for p in (OUT/'PAUSE',D/'PAUSE',ROOT/'PAUSE')),'owner pause, stop at committed boundary')
    own=sum(p.stat().st_blocks*512 for p in D.rglob('*') if p.is_file())
    need(own<48*(1<<20),'private checkpoint cap')
    return storage.guard(cpu=cpu)

def certify_train_only():
    need(storage.sha(D/'qualification.json')==trusted,'unverified one-step source implementation')
    q=storage.read(D/'qualification.json');k=storage.read(D/'input-only.json')
    need(q['F36_cold']==storage.sha(OLD) and q['f38_bank']==storage.sha(D/'input-only.json')
         and k['plan_sha']==storage.sha(blueprint) and not k['held_score_access']
         and q['qualification_code']==storage.sha(Path(__file__).with_name('conditional_horizon_F38_qualification.py')),
                   'native proof/data/source mismatch')
    p=D/'train.npz';need(storage.sha(p)==k['proof']['train']['artifact_sha'],'train bank drift')
    with np.load(p,allow_pickle=False) as t:
        x,y,m=(T.from_numpy(t[key].astype(np.int64)) for key in ('x','latent_targets_full','supervised_locations'))
    return q,(x.reshape(-1,W),y.reshape(-1,W),m.repeat_interleave(2,dim=0)),p

def after_resume(pack,p):
    need(p is not None and set(p['model'])==set(p['optimizer'])==set(ARMS),'incomplete prior optimizer state')
    for key,(a,b) in pack.items():
        a.load_state_dict(p['model'][key],strict=True); b.load_state_dict(copy.deepcopy(p['optimizer'][key]))
        need(query.warm.exact(a.state_dict(),p['model'][key]) and query.warm.exact(b.state_dict(),p['optimizer'][key]),
             'committed checkpoint restore is not exact')

def monitor_payload(records):
    return {k:[v['cpu'] for v in rows] for k,rows in records.items()}

def one(seed,proof,d,p):
    own=ROOT/f's{seed}';own.mkdir(mode=0o700,parents=True,exist_ok=True)
    tag=own/'plan.json'; cp=own/'resume.pt'; done=own/'complete.json'
    x,y,positions=d
    parent=initial(seed)
    need(parent['resume']==proof['receipts'][str(seed)]['continuously_frozen_parent'],'outcome-dependent warm start')
    pre=resource(True)
    fixed=dict(code=storage.sha(Path(__file__)),protocol=storage.sha(blueprint),qualification=trusted,train_bank=storage.sha(p),
               device='Mac arm64 CPU one physical PyTorch thread',actual_update_plan=STOP,physical_per_update=8,graded_per_update=4,
               cursor_base=H0,block=BLOCK,save_steps=list(MARK),native_source=storage.sha(Path(__file__).with_name('conditional_horizon_F38_qualification.py')),
               actor_arms=list(ARMS),per_row_target_mass=K,per_update_batch=BATCH,same_bce_weight=0.,seed=seed,
               warm_parent={n:parent[n] for n in ('resume','weights','complete')},scope='TRAIN only; no dev tuning/held prediction',
               clock='from mask assembly through actual optimizer commit; excludes snapshots/data setup and admission')
    if tag.exists():need(storage.read(tag)==fixed,'exact prospective source signature changed')
    else:storage.put(tag,fixed)
    stamp=storage.sha(tag)
    if done.exists():
        a=storage.read(done);need(a['plan']==stamp and a['resume']==storage.sha(cp),'lost verified terminal fit')
        print('already sealed exact original F38',seed,storage.sha(done),flush=True);return a
    pack={k:active(parent,seed,W) for k in ARMS}
    u=0;curr={a:0. for a in ARMS};wall=curr.copy();report={a:[] for a in ARMS}
    draws=0;trace=dig_bytes(b'EBR ordinary F38 frozen draws'); ever={a:{} for a in ARMS}
    if cp.is_file():
        last=T.load(cp,map_location='cpu',weights_only=True);need(last['plan']==stamp and 0<last['step']<=STOP and last['step']%BLOCK==0,'wrong precommit')
        u=last['step'];after_resume(pack,last);curr=last['train_cpu'];wall=last['train_wall'];report=last['chronology'];ever=last['snapshots'];trace=last['trace'];draws=last['draws']
        need(draws==u*BATCH and all(len(v)==u//BLOCK for v in report.values()),'prior tape/dose count wrong')
        print('actual exact continuation',seed,u,flush=True)
    last_check=time.monotonic()
    for step in range(u+1,STOP+1):
        a=H0+step; j=T.from_numpy(source_batch(seed,a).choice(len(x),size=BATCH,replace=False))
        g=x[j]; yy=y[j]; pp=positions[j]
        draws+=len(j)
        trace=dig_bytes(bytes.fromhex(trace)+j.numpy().tobytes())
        identical=None;rc={}
        for role in ORDER[(step-1)%len(ORDER)]:
            k=ARMS.index(role); model,opt=pack[role]
            before=time.process_time(); anchor=time.monotonic()
            z=labels(yy,pp[:,k,:]);need(((z!=-100).sum(1)==K).all(),'actual marked mass drifted')
            l,measure,o,r,_,t=prepare(model,opt,g,z,seed,a)
            norm=query.warm.optimize(model,opt,l)
            wall[role]+=time.monotonic()-anchor;curr[role]+=time.process_time()-before
            check=(r,len(j),K,sum(t.values()),t.get('graded',0))
            need(T.equal(r,T.random.get_rng_state()),'optimizer changed symmetric random stream')
            if identical is None:identical=check
            else:need(T.equal(check[0],identical[0]) and check[1:]==identical[1:],'actual stochastic/dose eligibility differs')
            rc[role]=dict(step=step,cpu=curr[role],wall=wall[role],loss=float(l.detach()),pre_clip=float(norm),
                     native_lm=float(measure['lm_loss']),native_aux=float(measure['aux_loss']),
                     actual_fixed_labels=K*BATCH*step,actual_calls=8*step,current_tape_sha=trace)
        if step%BLOCK==0:
            for role,(model,opt) in pack.items():
                report[role].append(rc[role])
                if step not in MARK:continue
                q=own/f'{role}-{step}.pt'
                if q.is_file():
                    m=T.load(q,map_location='cpu',weights_only=True)
                    need(m['plan']==stamp and m['step']==step and query.warm.exact(m['weights'],model.state_dict()),'interrupted training did not yield exact model bytes')
                else:storage.atomic_t(q,dict(plan=stamp,step=step,weights=model.state_dict()))
                ever[role][str(step)]=storage.sha(q)
            storage.atomic_t(cp,dict(plan=stamp,step=step,model={a:model.state_dict() for a,(model,_) in pack.items()},
                  optimizer={a:opt.state_dict() for a,(_,opt) in pack.items()},train_cpu=curr,train_wall=wall,
                  chronology=report,tape_seed=seed,trace=trace,draws=draws,snapshots=ever))
            storage.put(own/'active.json',dict(step=step,goal=STOP,pid=os.getpid(),epoch=time.time(),
                                  actual_cpu=curr,draws=draws,capacity_predecessor=pre,trace=trace))
            print('F38 committed', seed,step,{n:round(v,3) for n,v in curr.items()},flush=True)
            resource(False)
            if time.monotonic()-last_check>=40:pre=resource(True);last_check=time.monotonic()
    last=T.load(cp,map_location='cpu',weights_only=True)
    need(last['step']==STOP and last['draws']==STOP*BATCH and last['plan']==stamp and last['trace']==trace,
         'no actual terminal fit commit')
    storage.put(done,dict(plan=stamp,resume=storage.sha(cp),seed=seed,train_cpu=curr,
       train_measured_wall=wall,calls={m:8*STOP for m in ARMS},training_labels={m:K*BATCH*STOP for m in ARMS},
       common_draws=draws,trace=trace,checkpoints=ever,qualification=trusted,total_new_steps=STOP))
    print('F38 sealed native',seed,storage.sha(done),flush=True)
    return storage.read(done)

def main():
    T.set_num_threads(1);need(T.get_num_threads()==1,'wrong compute lease')
    q,data,p=certify_train_only();ROOT.mkdir(mode=0o700,parents=True,exist_ok=True)
    f=ROOT/'complete.json'
    need(not f.exists(),'fit already terminal, do not duplicate')
    with (ROOT/'fit.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        for s in SEEDS:one(s,q,data,p)
        receipt={str(s):storage.sha(ROOT/f's{s}/complete.json') for s in SEEDS}
        storage.put(f,dict(seeds=receipt,qualification=trusted,scope='paired exact TRAIN, no grades',runtime='native Mac target all 640',
                           writer=storage.sha(Path(__file__)),bank=storage.sha(p),actual_fits=6))
        print('F38 all six closed',storage.sha(f),flush=True)
if __name__=='__main__':main()
