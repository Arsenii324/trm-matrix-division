"""L19 single isolated native actor fit, train bank only. All profile and tape settings locked."""
import argparse,fcntl,hashlib,math,os,resource,sys,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import l19_data as d
import train as t
import ramp
from bench_bank import check,read,sha,put
HERE=d.HERE;OUT=d.OUT; ROOT=d.ROOT
MODELS=t.MODELS; SEEDS=t.SEEDS; B=8; STOP=384; STAGES=(96,192,384)
PROFILE={a:'ramp-all' for a in MODELS}
INFER_MUL={'strm':1.,'attention':1.,'pairs':1.5}
def sources():
    p=(HERE/'plan.md',Path(__file__),Path(d.__file__),Path(t.__file__),Path(ramp.__file__))
    return {str(x.relative_to(ROOT)):sha(x)for x in p}|t.source_shas()
def raster(seed):
    r=np.random.default_rng(np.random.SeedSequence([seed,79975069]))
    tape=[]
    for j in range(STOP):
        lo,hi=(8,17) if j<96 else ((14,26) if j<192 else (24,36))
        draw=r.choice(d.PLANS['train'][1],size=B,replace=False)
        view=r.integers(0,2,size=B)
        k=int(r.integers(lo,hi+1))
        rng=int(r.integers(1<<63))
        tape.append((draw,view,k,rng))
    return tape
def seed_sha(seed,tape):
    return hashlib.sha256(b''.join(np.asarray((*ix,*v,k,r),dtype='<i8').tobytes()for ix,v,k,r in tape)).hexdigest()
def host(leaf):
    v=os.statvfs(OUT); available=v.f_frsize*v.f_bavail
    check(available>2*(1<<30) and not (OUT/'PAUSE').exists() and not (leaf/'PAUSE').exists(),'out of reservation/local pause')
def folder(a,h,s):
    return OUT/'fits'/f'{a}-T{h}-s{s}'
def rss():
    v=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return v if sys.platform=='darwin' else v*1024
def init(a,seed):
    return ramp.init(a,seed,PROFILE[a])
def physical(model,a,k,batch,y,optim,instrument):
    if a=='strm':t.net.TRAIN_STEPS[a]=k
    ramp.steps(model,a,PROFILE[a],d.N,k,8)
    model.train()
    optimizer=optim
    obj=model.block if a=='strm' else t.inner(model).level
    calls=[]
    def count(_,x,out):
        calls.append((x[0].shape[0],bool(torch.is_grad_enabled())))
    optim.zero_grad(set_to_none=True)
    hand=obj.register_forward_hook(count)if instrument else None
    try:
        loss=model.loss(batch,y)
        check(bool(torch.isfinite(loss)),f'{a} nonfinite loss')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optim.step()
    finally:
        if hand:hand.remove()
    if instrument:
        actual=[(B,False)]*(k-8)+[(B,True)]*8
        if a!='strm':actual=[(2*B,False)]*k+actual
        check(actual==calls,f'{a} physical rollouts differ from declared budget')
    return float(loss.detach()),float(norm),calls
def runner(a,h,seed):
    p=folder(a,h,seed);p.mkdir(parents=True,exist_ok=True)
    with (p/'lease').open('a')as f,patch.object(t.net,'unpack',t.unpack),patch.object(t.net.RawRows,'bind',t.bind):
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_locked(a,h,seed,p)
def run_locked(a,h,seed,p):
    host(p); line=p/'complete.json';resume=p/'resume.pt'
    x=d.load('train',h); tape=raster(seed)
    m,src=init(a,seed);adam=torch.optim.AdamW(m.parameters(),lr=t.SOURCE_LR[a]*.25,weight_decay=.01)
    manifest=dict(family=a,Htrain=h,seed=seed,ambient=d.N,profile=PROFILE[a],parent_sha=src,
                  training_role='train only',step_count=STOP,batch=B,differentiated_last=8,shared_tape=seed_sha(seed,tape),
                  data_sha=sha(OUT/f'data/train-H{h}.npz'),preheld_data_seal=sha(OUT/'data/registration.json'),
                  source_hashes=sources(),stack=t.stack_info(),initial_weights=t.fp(m))
    if line.exists():
        r=read(line);check(r['manifest']==manifest,'complete from other literal source')
        check(all(sha(p/q)==x for q,x in r['stages'].items()),'saved fit stage corrupted')
        print('already terminal, no refit',p.name,line,flush=True)
        return
    step=0;clocks=(0.,0.);init_report=None;rows=[]
    if resume.is_file():
        f=torch.load(resume,map_location='cpu',weights_only=True)
        check(f['manifest']==manifest,'resume changed exact data, parent, backend or code')
        check(0<f['step']<=STOP and f['step']%12==0,'bad atomic optimizer age')
        m.load_state_dict(f['state'],strict=True);adam.load_state_dict(f['optimizer'])
        if a!='strm':t.inner(m).load_explore_state_dict(f['sxm'])
        check(t.fp(m)==f['state_sha'],'resume state identity lost')
        step=f['step'];clocks=f['cpu_s'],f['optimizer_wall_s'];init_report=f['first_physical']; rows=f['history']
        print('restored',a,h,seed,step,flush=True)
        if step in STAGES and not (p/f'{step}.pt').exists():
            t.save(p/f'{step}.pt',{'manifest':manifest,'record':rows[-1],'state':m.state_dict()})
    else:
        put(p/'admission.json',dict(manifest=manifest,physical_pid=os.getpid(),start_epoch=time.time()))
    fit_wall=time.perf_counter();wall_old=rows[-1]['active_chunk_wall_including_checkpoints_s']if rows else 0.
    for j in range(step,STOP):
        ix,v,k,rng=tape[j]
        b=t.tensors(x['A'][ix],x['b'][ix,v],x['known'][ix],'train')
        y=torch.from_numpy(x['truth'][ix,v].copy()).long()
        # Same per-update pseudorandom stream start, avoiding a long episode silently changing future batches' randomness.
        torch.manual_seed(rng)
        it=j+1
        rate=min(it/12,1.)*(.30+.70*(1+math.cos(math.pi*max(it-12,0)/(STOP-12)))/2)
        adam.param_groups[0]['lr']=t.SOURCE_LR[a]*.25*rate
        c,time0=time.process_time(),time.perf_counter()
        loss,g,actual=physical(m,a,k,b.batch(torch.arange(B)),y,adam,it==1)
        clocks=clocks[0]+time.process_time()-c,clocks[1]+time.perf_counter()-time0
        if actual:init_report=actual
        if it%12==0:
            check(bool(init_report),'no measured first actual model calls')
            step_sum=sum(z[2]for z in tape[:it])
            ex={int(q)for ix0,_,_,_ in tape[:it]for q in ix0}
            row=dict(step=it,cpu_s=clocks[0],optimizer_wall_s=clocks[1],active_chunk_wall_including_checkpoints_s=wall_old+time.perf_counter()-fit_wall,
                     latest_loss=loss,unclipped_grad_norm=g,presented_formula_draws=it*B,unique_geometries_seen=len(ex),
                     free_positions=B*it*h,reported_native_module_calls=step_sum*(1 if a=='strm'else 2),
                     actual_case_latent_step_budget=step_sum*B*(1 if a=='strm'else 3),rss_bytes=rss(),state_sha=t.fp(m))
            rows.append(row)
            t.save(resume,row|{'manifest':manifest,'state':m.state_dict(),'optimizer':adam.state_dict(),
                'history':rows,'sxm':None if a=='strm'else t.inner(m).explore_state_dict(),'first_physical':init_report})
            put(p/'progress.json',row|{'resume_sha':sha(resume)})
            print('fit',a,h,seed,it,round(clocks[0],4),round(clocks[1],4),round(loss,4),len(ex),flush=True)
            host(p)
            if it in STAGES:
                t.save(p/f'{it}.pt',{'manifest':manifest,'record':row,'state':m.state_dict()})
    q={f'{it}.pt':sha(p/f'{it}.pt') for it in STAGES}
    put(line,dict(manifest=manifest,stages=q,first_physical=init_report,history=rows))
    print('model terminal',p.name,sha(line),'actual train cap',STOP,flush=True)
def verified(a,h,s,ep):
    p=folder(a,h,s);term=read(p/'complete.json');fname=f'{ep}.pt'; f=p/fname
    check(ep in STAGES and sha(f)==term['stages'][fname],'locked checkpoint differs')
    return f,term
def load(a,h,s,ep):
    f,term=verified(a,h,s,ep)
    m,w=init(a,s)
    ck=torch.load(f,map_location='cpu',weights_only=True)
    check(ck['manifest']==term['manifest'] and term['manifest']['parent_sha']==w and ck['record']['step']==ep,'checkpoint/case mismatch')
    m.load_state_dict(ck['state'],strict=True)
    check(ck['record']['state_sha']==t.fp(m),'model weights raw fingerprint changed')
    return m,sha(f),ck['record']
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--actor',required=True,choices=MODELS)
    arg.add_argument('--train-h',type=int,required=True,choices=d.TRAIN)
    arg.add_argument('--seed',type=int,required=True,choices=SEEDS)
    v=arg.parse_args();torch.set_num_threads(1)
    runner(v.actor,v.train_h,v.seed)
if __name__=='__main__':main()
