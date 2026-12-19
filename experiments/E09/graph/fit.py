"""Resumable single-thread paired development/confirmation fits for the locked graph arms."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time

import numpy as np
import torch

from net import (ROOT,HERE,WIDTH,TRAIN_STEPS,GRADED,build,graph_tensors,require,vendor)
from preflight import fingerprint
sys.path.insert(0,str(ROOT/'experiments/E09/cram'))
from core import raw,put,read,sha,npz

OUT=ROOT/'artifacts/E09/graph'
E07=ROOT/'artifacts/E07'
CRAM=ROOT/'artifacts/E09/cram'
DEPS_LOCK=OUT/'preflight.json'
SEEDS=(11,29,53)
STAGES=(200,800,1600,3200,6400,12800)
SAVE=100
HORIZON=12800
LR=.0014
BATCH=48


def atomic_checkpoint(path,obj):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        torch.save(obj,f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def guard():
    def cmd(*a):
        p=subprocess.run(a,capture_output=True,text=True,timeout=8)
        return p.stdout.strip()
    mem=cmd('/usr/bin/memory_pressure','-Q')
    thermal=cmd('/usr/bin/pmset','-g','therm')
    free=re.search(r'System-wide memory free percentage:\s*(\d+)',mem)
    freq=re.search(r'CPU_Speed_Limit\s*=\s*(\d+)',thermal)
    have=free is not None
    status=dict(local_epoch=time.time(),memory_free_pct=int(free.group(1)) if have else None,
                speed_limit_pct=int(freq.group(1)) if freq else None,
                thermal_warnings=thermal,load=list(os.getloadavg()),
                limit='one Torch thread; pause at atomic boundary if active-use/thermal/memory guard trips')
    ok=have and int(free.group(1))>=15 and (freq is None or int(freq.group(1))>=80) and not (OUT/'PAUSE').exists()
    status['force_pause']=not ok
    return status


def raw_witness(d,board):
    require(board.ndim==3 and board.shape[0]==len(d['ids']) and board.shape[-1]==16 and
            np.isin(board,[0,1]).all(),'non-binary or misaligned graph predictions')
    h=d['known']
    require(((h[:,None]<0)|(h[:,None]==board)).all(),'observed pins changed')
    eq=((d['A'][:,None,:6]*board[:,:,None]).sum(-1)%2)==d['b'][:,None,:6]
    return eq.all(-1),eq.sum(-1)


def step_rng(seed,batch):
    return int(np.random.SeedSequence([941715,seed,batch]).generate_state(1,dtype=np.uint64)[0])


def inference(model,method,inp,seed,cap,alpha,starts=1):
    """No fitted inputs except raw A/RHS/pins. Starts fixed across depths/caps/arms."""
    model.eval()
    rawbits=[]; energies=[]; init=[]
    t=time.monotonic()
    with torch.no_grad(),torch.random.fork_rng(devices=[]):
        for j,ix in enumerate(torch.arange(len(inp.pins)).split(64)):
            batch=inp.batch(ix.repeat_interleave(starts))
            if method=='strm':
                require(starts==1,'do not multiply deterministic outputs')
                bits=model(batch,cap)[0].argmax(-1)
            else:
                inner=model.head.model.inner
                token=inner.embed_tokens.bind(batch)
                gen=torch.Generator().manual_seed(step_rng(seed,j))
                z0=torch.randn((len(token),16,WIDTH),generator=gen)
                from hashlib import sha256
                init.append(sha256(z0.numpy().tobytes()).hexdigest())
                p=vendor.SegmentPlan(cycles=cap,noise_scale=z0.new_tensor(0.),step_size=z0.new_tensor(alpha))
                z,logits,q,_=inner.rollout(z0,{'inputs':token},p,noise=[torch.zeros_like(z0)]*cap)
                bits=logits.argmax(-1)
                if starts>1:
                    en=inner.level.energy(inner.level.normalize_descent_state(z),
                        inner.input_embeddings(token),inner.cos_sin()).view(-1,starts)
                    require(bool(torch.isfinite(en).all()),'invalid pool energy')
                    energies.append(en.numpy())
            rawbits.append(torch.where(batch.pins>=0,batch.pins,bits).byte().view(-1,starts,16).numpy())
    return dict(bits=np.concatenate(rawbits),energy=np.concatenate(energies) if energies else None,
                start_sha256=init,seconds=time.monotonic()-t)


def fit(method,route,seed,limit):
    require(limit in STAGES and seed in SEEDS and method in TRAIN_STEPS,'unregistered training request')
    torch.set_num_threads(1)
    g=guard()
    require(not g['force_pause'],f'Mac guard declined new work: {g}')
    d=read(DEPS_LOCK)
    for k,v in d['source_sha256'].items():
        require(sha(ROOT/k)==v,'graph preflight sources changed')
    roles=read(CRAM/'lock.json')
    require(roles['dev_sha']==sha(CRAM/'dev.npz') and roles['dependencies']['train_sha']==sha(E07/'train.npz'),
            'training or development bank changed')
    alpha=d['alpha']
    work=OUT/f'{method}-{route}-s{seed}'
    work.mkdir(parents=True,exist_ok=True)
    operational=time.monotonic()
    with (work/'.fit.lock').open('a') as gate:
        fcntl.flock(gate.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        train=raw(E07/'train.npz',labels=True)
        dev=raw(CRAM/'dev.npz')
        x=graph_tensors(train,'train')
        y=torch.from_numpy(train['y']).long()
        xdev=graph_tensors(dev,'dev')
        sched=np.random.default_rng(349100+seed).integers(len(train['ids']),size=(HORIZON,BATCH))
        from hashlib import sha256
        torch.manual_seed(seed)
        m=build(method,route=='masked',alpha)
        opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=.01)
        provenance=dict(method=method,route=route,seed=seed,alpha=alpha,train_steps=TRAIN_STEPS[method],
                grad_steps=GRADED[method],params=sum(p.numel() for p in m.parameters()),
                initial_sha=fingerprint(m.state_dict()),train_sha=sha(E07/'train.npz'),dev_sha=sha(CRAM/'dev.npz'),
                preflight_sha=sha(DEPS_LOCK),script_sha=sha(Path(__file__)),index_batch_sha=sha256(sched.tobytes()).hexdigest(),
                horizon_plan=HORIZON,math_precision='torch.float32',paired_start_seed=seed,
                torch=str(torch.__version__),numpy=str(np.__version__),threads=torch.get_num_threads())
        last=work/'resume.pt'
        st=0
        fit_s=0.
        history=[]
        if last.exists():
            s=torch.load(last,map_location='cpu',weights_only=True)
            require(s['provenance']==provenance and s['step']%SAVE==0,'bad scoped resume checkpoint')
            m.load_state_dict(s['model'],strict=True)
            opt.load_state_dict(s['optimizer'])
            torch.random.set_rng_state(s['rng'])
            if method=='ebr':
                m.head.model.inner.load_explore_state_dict(s['sxm'])
            require(fingerprint(m.state_dict())==s['state_sha'],'resume state identity lost')
            st,fit_s,history=(s[k] for k in ('step','fit_s','history'))
            print('resumed',method,route,seed,st,flush=True)
        if st>=limit:
            require((work/f'dev-{limit}.json').exists(),'checkpoint lacks registered dev receipt, use allowed continuation')
            print('already reached',method,route,seed,st,flush=True)
            return
        t=time.monotonic()
        interim=dict(last_guard=g)
        for k in range(st+1,limit+1):
            m.train()
            lr=LR*(.2+.4*(1+math.cos(math.pi*(k-1)/HORIZON)))
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            ix=torch.from_numpy(sched[k-1])
            val=m.loss(x.batch(ix),y[ix])
            require(bool(torch.isfinite(val)),f'non-finite objective at {k}')
            val.backward()
            gnorm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if k%SAVE==0:
                fit_s+=time.monotonic()-t
                g=guard()
                history.append(dict(step=k,training_s=fit_s,loss=float(val.detach()),grad_norm=float(gnorm),
                                rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),guard=g))
                p=m.state_dict()
                sxm=m.head.model.inner.explore_state_dict() if method=='ebr' else None
                atomic_checkpoint(last,dict(provenance=provenance,step=k,fit_s=fit_s,history=history,model=p,
                                  optimizer=opt.state_dict(),rng=torch.random.get_rng_state(),sxm=sxm,
                                  state_sha=fingerprint(p)))
                print(method,route,seed,k,f'{fit_s:.2f}s',f'{float(val.detach()):.5f}',flush=True)
                if k in STAGES:
                    cp=work/f'{k}.pt'
                    atomic_checkpoint(cp,dict(provenance=provenance,step=k,state=p))
                    # Store exact board outcomes at the locked common primary cap on development, no oracle input.
                    r=inference(m,method,xdev,seed,8,alpha,starts=1)
                    good,eq=raw_witness(dev,r['bits'])
                    art=work/f'dev-{k}.npz'
                    npz(art,ids=dev['ids'],bits=r['bits'],valid=good,rows_correct=eq)
                    stage=dict(checkpoint_sha=sha(cp),prediction_sha=sha(art),fit_s=fit_s,
                          eval_s=r['seconds'],wall_since_job_start_s=time.monotonic()-operational,
                          counts={str(e):dict(n=int((dev['pos'].max(1)==e).sum()),
                            whole=int(good[dev['pos'].max(1)==e].sum()),
                            correct_rows=int(eq[dev['pos'].max(1)==e].sum())) for e in (1,3,6)},
                          start_sha256=r['start_sha256'],history=history.copy(),guard=g)
                    put(work/f'dev-{k}.json',stage)
                    print('development',method,route,seed,k,stage['counts'],flush=True)
                if g['force_pause']:
                    print(f'Paused at committed update {k}, no more steps.',flush=True)
                    raise SystemExit(75)
                t=time.monotonic()


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('method',choices=tuple(TRAIN_STEPS))
    args.add_argument('route',choices=('dense','masked'))
    args.add_argument('seed',type=int,choices=SEEDS)
    args.add_argument('--until',type=int,choices=STAGES,required=True)
    x=args.parse_args()
    fit(x.method,x.route,x.seed,x.until)
