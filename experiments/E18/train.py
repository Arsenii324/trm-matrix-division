"""One registered E18 train/development actor. Never opens held data."""
import argparse, datetime, fcntl, hashlib, math, os, resource, sys, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
import bench_bank as bank
from bench_bank import check,put,read,sha

HERE=bank.HERE; ROOT=bank.PROJECT; OUT=bank.OUT
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/E09/graph'),str(ROOT/'experiments/E10')]
import net, arms
ORIG_ATTENTION=arms.make
sys.path.insert(0,str(ROOT/'experiments/E10/pairs'))
import context

MODELS=('strm','attention','pairs')
PROFILES=('short','reach','credit','alternate')
SEEDS=tuple(map(int, __import__("os").environ["E18_FIT_IDS"].split(",")))
CAPS=(8,16,24,32,48,64,96,128)
STAGES=(48,192,384)
STACK=('net.py','graph-operator-before-wide; no rotary use')
SOURCE_ALPHA={'strm':0.,'attention':64.,'pairs':32.}
SOURCE_LR={'strm':.0014,'attention':.003,'pairs':.0014}
B=8; HOLDMAX=384
MP=1<<20
GATES={s:f'artifacts/E10/{"clampfast" if s=="attention" else "pairs/high"}' for s in MODELS if s!='strm'}
def named_parent(a,s):
    return ROOT/(f'artifacts/E09/graph/strm-masked-s{s}/12800.pt' if a=='strm'
                 else f'{GATES[a]}/ebr-masked-s{s}/12800.pt')
def actor_inventory():
    r={}
    for s in SEEDS:
        for a in MODELS:
            p=named_parent(a,s);v=read(p.with_name('dev-12800.json'))
            q=sha(p);check(q==v['checkpoint_sha'],'original trained checkpoint changed')
            r[f'{a}-{s}']={'path':str(p.relative_to(ROOT)),'sha':q,'source_steps':12800,'source_batch':48}
    put(OUT/'original-parents.json',r)
    return r
def unpack(x):
    m=(x.shape[-1]-3)//2
    check(m>=6 and x.shape[-1]==2*m+3,'exact integral graph tensor shape')
    return x[...,:3],(x[...,3:3+m]>.5).transpose(1,2),x[:,0,3+m:]
def bind(self,batch):
    n=batch.inputs.pins.shape[-1]
    if self._bound is not batch.inputs:
        self._bound=batch.inputs
        self.flat=batch.inputs.features.flatten(0,1)
    return (batch.ix[:,None]*n+torch.arange(n)[None]).long()
class FixedScale(arms.FixedInputs):
    """Same local scalar graph; fixed reference-size species denominators only."""
    def forward(self,z,x,cos_sin):
        pins,A,rhs=net.unpack(x)
        check(self.mode=='clamp','wrong source attention adaptation')
        v=z*pins[...,:1]+self.strength*self.pins(pins)
        f=self.strength*self.rhs(torch.stack((1-rhs,rhs),-1))
        v,f=self.block(v,f,A,True)
        v=self.n_head(v).squeeze(-1)
        f=self.f_head(f).squeeze(-1)
        # Match old floating point evaluation at exactly original width.
        return (v.mean(-1) if v.shape[-1]==16 else v.sum(-1)/16)+(f.mean(-1) if f.shape[-1]==6 else f.sum(-1)/6)
def tensors(A,rhs,known,role):
    # Raw incidence, actual RHS and observed values only. Nothing inferred for the model.
    a=torch.from_numpy(np.ascontiguousarray(A)).float()
    v=torch.from_numpy(np.ascontiguousarray(rhs)).float()
    p=torch.from_numpy(np.ascontiguousarray(known)).long()
    check(a.ndim==3 and a.shape[:2]==v.shape and (a.shape[0],a.shape[2])==tuple(p.shape),'pack input shape')
    inputs=net.tasks.Inputs('xor',role,
       torch.cat((F.one_hot(p+1,3).float(),a.transpose(1,2),v[:,None,:].expand(-1,p.shape[1],-1)),dim=-1),p)
    return inputs
def init_actor(a,s,profile='reach',frozen=False):
    inventory=read(OUT/'original-parents.json')
    v=inventory[f'{a}-{s}']; f=ROOT/v['path']
    check(v['sha']==sha(f) and v['source_steps']==12800 and v['source_batch']==48,'parent did not replay')
    torch.manual_seed(s)
    if a=='strm':
        m=net.GraphStrm(True)
    elif a=='attention':
        # context assigns shared arms.ARMS on import; restore original attention choice locally.
        with patch.dict(arms.ARMS,clampfast=('clamp',4.,64,.003,3)):
            m=ORIG_ATTENTION('clampfast')
    else:
        m=context.make('high')
    dto=torch.load(f,map_location='cpu',weights_only=True)
    check(dto['provenance']['seed']==s and dto['step']==12800,'checkpoint identity or training provenance')
    m.load_state_dict(dto['state'],strict=True)
    if profile=='alternate' and not frozen:
        if a=='attention':
            energy=inner(m).level.energy
            # This changes the normalization operation only. No constructor, optimizer or RNG change.
            check(type(energy) is arms.FixedInputs,'unexpected attention scalar before normalization intervention')
            energy.__class__=FixedScale
        elif a=='strm':
            m.rates.copy_(torch.logspace(0,-math.log10(16),m.width))
    return m,v['sha']
def inner(m):
    return m.head.model.inner
def alpha(a,profile,mult=1.):
    return SOURCE_ALPHA[a]*mult*(.5 if a=='pairs' and profile=='alternate' else 1.)
def setsteps(m,a,profile,n,k,g):
    if a=='strm':
        net.GRADED['strm']=g
        return
    i=inner(m);cfg=i.config
    check(cfg is m.head.model.config and cfg is i.level.config,'vendor config alias changed')
    check(1<=cfg.convergence_window<=g<=k and not cfg.noisy_solution_init and cfg.explore_k==2
          and not cfg.energy_compile and not cfg.descent_wrapper_compile,'unexpected config flags in exact source')
    a0=alpha(a,profile)
    update=dict(seq_len=n,cycles=k,randomize_min_cycles=k,reset_cycles_low=k,reset_cycles_high=k,
                grad_cycles=g,step_size=a0,step_size_low=a0*2/3,step_size_high=a0*7/6)
    # Pydantic validates on each assignment; replace the whole shared validated config atomically.
    v=type(cfg)(**(cfg.model_dump()|update))
    i.config=i.level.config=m.head.model.config=v
    if profile=='credit':
        # Measure a longer gradient tape keeping the same last-three term count and ramp weights.
        core=m.head.model
        if not hasattr(core,'_e18_same_direct_labels'):
            old=core._interior_loss
            def interior(t,rows,metrics):
                check(len(t)>=3,'more credit must keep three native direct losses')
                return old(t[-3:],rows,metrics)
            core._interior_loss=interior
            core._e18_same_direct_labels=True
def fp(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():
        h.update(k.encode());h.update(v.detach().numpy().tobytes())
    return h.hexdigest()
def save(p,obj):
    tmp=p.with_name(p.name+f'.{os.getpid()}.part')
    with tmp.open('xb') as f:
        torch.save(obj,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def role(sp):
    p=OUT/'data'; lock=read(p/'registration.json')
    check(set(lock['development_only'])=={'train','dev'},'need locked train and dev only')
    if sp=='held':
        tab=read(p/'held-receipt.json')
        check(tab['registration']==sha(p/'registration.json') and tab['selector_sha']==sha(OUT/'selection.json'),'wrong held custody')
        source=tab['manifest']
    else:
        check(sp in ('train','dev'),'out-of-scope split')
        source=lock['development_only'][sp]
    d={}
    for h in bank.HSET:
        path=p/f'{sp}-H{h}.npz'
        check(source[str(h)]['sha']==sha(path),'split not frozen')
        with np.load(path,allow_pickle=False) as t:
            d[h]={k:t[k] for k in ('A','b','known','ids','truth','order','root','skeleton')}
        check(d[h]['A'].shape==(bank.COUNT[sp],h,2*h+1),'data shape qualification')
    return d
def make_schedule(seed):
    r=np.random.default_rng(np.random.SeedSequence([seed,83129]))
    result=[]
    for group in range(HOLDMAX//3):
        for h in r.permutation(bank.HSET):
            ix=r.choice(bank.COUNT['train'],size=B,replace=False)
            ver=r.integers(0,2,size=B)
            cap=int(r.integers(h,math.ceil(1.5*h)+1))
            result.append((int(h),ix,ver,cap))
    return result
def sched_bytes(sched):
    return b''.join(np.asarray((h,q,*ix,*ver),dtype='<i8').tobytes() for h,ix,ver,q in sched)
def train_config(a,prof,h,k):
    g=4 if a=='strm' else 3
    if prof=='short':return (8 if a=='strm' else 6),g
    if prof=='credit':return k,8
    return k,g
def clock():
    return dict(cpu=time.process_time(),wall=time.perf_counter())
def rss():
    v=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return v if sys.platform=='darwin' else v*1024
def stats(tok):
    check(bool(torch.isfinite(tok).all()),'actor emitted nonfinite logits')
    return float(tok.detach().abs().max())
def trace(m,a,item,seed,h,prof='reach',mult=1.,caps=CAPS,batchsize=8,only_one=False):
    """One native trajectory; no readout scores, constraint checker or truth influences inference."""
    A,b,known=tuple(item[k] for k in ('A','b','known'))
    Q=len(A); n=2*h+1; cap=int(max(caps)); flat_outputs=[]; ms=[]
    check(tuple(sorted(set(caps)))==tuple(caps) and cap>0,'caps invalid')
    m.eval(); g=4 if a=='strm' else 3
    if a!='strm':
        # Native EnergyDescent uses cfg.step_size in eval, not SegmentPlan.step_size.
        i=inner(m);i.config.step_size=alpha(a,prof,mult)
        check(i.level.config.step_size==alpha(a,prof,mult),'physical alpha not installed')
    starts={}; L=0
    @torch.no_grad()
    def one(j,aA,bv,pp,view):
        x=tensors(aA,bv,pp,'eval')
        lot=x.batch(torch.arange(len(aA)))
        if a=='strm':
            trace0=[]
            def keep(mod,args,result):
                zz=result[0]
                z=trace0[-1] if trace0 else m.start.expand_as(zz)
                trace0.append(z+m.rates[None,None]*(zz-z))
            if only_one:
                return m(lot,cap)[0][:,None]
            hook=m.block.register_forward_hook(keep)
            fun=lambda:m(lot,cap)[0]
            decode=lambda z:m.read(net.vendor.rms_norm(z[...,m.width//2:],1e-5))
        else:
            tok=i.embed_tokens.bind(lot)
            gen=torch.Generator().manual_seed(int(np.random.SeedSequence([371208,seed,h,j]).generate_state(1,dtype=np.uint64)[0]))
            z0=torch.randn((len(lot.ix),n,32),generator=gen)
            q=bank.digest(z0.numpy().tobytes())
            if j in starts:
                check(q==starts[j],'paired views use different Gaussian starts')
            else: starts[j]=q
            plan=net.vendor.SegmentPlan(cycles=cap,noise_scale=z0.new_tensor(0.))
            fun=lambda:i.rollout(z0,{'inputs':tok},plan,noise=[torch.zeros_like(z0)]*cap)[1]
            if only_one:
                return fun()[:,None]
            trace0=[]
            hook=i.level.register_forward_hook(lambda md,args,z:trace0.append(z))
            decode=i.decode
        try:
            last=fun()
        finally:hook.remove()
        check(len(trace0)==cap,'not one physical rollout with registered length')
        out=torch.stack([decode(trace0[k-1]) for k in caps],1)
        check(torch.equal(last,out[:,-1]),'hooked and original endpoint logits differ')
        return out
    for v in (0,1):
        this=[]
        for j,start in enumerate(range(0,Q,batchsize)):
            sl=slice(start,start+batchsize)
            t=clock()
            pred=one(j,A[sl],b[sl,v],known[sl],v)
            dt=clock()
            ms.append((dt['cpu']-t['cpu'],dt['wall']-t['wall']))
            # torch.argmax semantics: tie return class 0. Verify ties separately.
            check(bool(torch.isfinite(pred).all()),'nonfinite output')
            p=torch.from_numpy(known[sl].copy())[:,None,:]
            logits=pred.numpy()
            this.append((np.where(p.numpy()>=0,p.numpy(),logits.argmax(-1)).astype(np.uint8),
                        (logits[...,0]==logits[...,1])&(p.numpy()<0)))
            L+=cap
        flat_outputs.append(tuple(np.concatenate([t[q] for t in this],0) for q in (0,1)))
    bits,ties=(np.stack(v,1) for v in zip(*flat_outputs,strict=True))
    check(bits.shape==(Q,2,len(caps),n) and ties.shape==bits.shape,'prediction byte shape')
    return bits,{'cpu_s':sum(v[0] for v in ms),'wall_s':sum(v[1] for v in ms),'actual_module_calls':L,
         'starts':starts,'n_independent_starts_per_view':1,'output_ties':int(ties.sum()),
         'batches_per_view':math.ceil(Q/batchsize),'batchsize':batchsize,'step_size':alpha(a,prof,mult),
         'statically_sized_tape_call':only_one,'includes_input_and_return_forward':True}

def grading(d,bits,h):
    known=d['known']
    check(bits.dtype==np.uint8 and np.isin(bits,[0,1]).all() and ((known[:,None,None]<0)|(bits==known[:,None,None])).all(),'invalid bits/pins')
    # Evaluate all exact equations independently of true-label match, then check equivalence on unique-completion data.
    eq=np.einsum('qhn,qvkn->qvkh',d['A'].astype(np.int16),bits.astype(np.int16))%2==d['b'][:,:,None,:]
    single=eq.all(-1)
    check(np.array_equal(single,(bits==d['truth'][:,:,None,:]).all(-1)),'unique witness grading discrepancy')
    far=d['order'][:,-1]; j=np.arange(len(known))
    far_correct=bits[j,:,:,far]==d['truth'][j,:,far][:,:,None]
    by_node=np.take_along_axis(bits,d['order'][:,None,None,:],axis=-1)
    truth=np.take_along_axis(d['truth'],d['order'][:,None,:],axis=-1)
    dcorrect=(by_node==truth[:,:,None,:]).all(1)
    return dict(n_geometry=len(known),both_whole=single.all(1).sum(0).tolist(),
                both_far=far_correct.all(1).sum(0).tolist(),total_exact_views=single.sum((0,1)).tolist(),
                correct_distances=dcorrect.sum((0,2)).tolist(),by_distance_both=dcorrect.sum(0).tolist())

def checkhost(out):
    check(not (OUT/'PAUSE').exists() and not (out/'PAUSE').exists(),'explicit pause gate')
    v=os.statvfs(OUT); available=v.f_bsize*v.f_bavail
    # Global workspace admission may reserve more, and is checked by platform controller before lance.
    check(available>=1024*MP+32*MP,'host reserve below experiment minimum')
def fit_job(a,prof,seed,limit):
    pp=OUT/'runs'/f'{a}-{prof}-s{seed}'
    pp.mkdir(parents=True,exist_ok=True)
    with (pp/'actor.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train_locked(a,prof,seed,limit,pp)
def stagegrade(m,a,prof,seed,dev,pp,k,cp,head):
    if k==48:
        ms=(1.,); caps=(8,16,32,64)
    else:
        ms=(1.,) if a=='strm' else (.5,1.,1.5)
        caps=CAPS
    metrics={}
    for mult in ms:
        metrics[str(mult)]={}
        for h,d in dev.items():
            raw,dt=trace(m,a,d,seed,h,prof,mult,caps)
            q=pp/f'dev-{k}-H{h}-m{mult}.npz'
            bank.savez(q,bits=raw,caps=np.asarray(caps),ids=d['ids'])
            metrics[str(mult)][str(h)]=grading(d,raw,h)|{'timing':dt,'bits_sha':sha(q)}
    put(pp/f'dev-{k}.json',{'profile':prof,'family':a,'seed':seed,'caps':caps,'k_opt':k,
      'model_sha':sha(cp),'measures':metrics,'checkpoint':str(cp.relative_to(OUT)),'train_receipt':head})
    print('dev',a,prof,seed,k,{m:[(g[h]['both_whole'][-1],g[h]['both_far'][-1]) for h in ('12','24','64')]
          for m,g in metrics.items()},flush=True)
def train_locked(a,prof,seed,limit,pp):
    check(limit in STAGES and seed in SEEDS,'unregistered update/seed')
    data=role('train'); dev=role('dev'); checkhost(pp)
    model,parent=init_actor(a,seed,prof)
    opt=torch.optim.AdamW(model.parameters(),lr=SOURCE_LR[a]*.6,weight_decay=.01)
    sch=make_schedule(seed); sch_sha=bank.digest(sched_bytes(sch))
    stepn=0; cpu=0.; wall=0.; calls={h:0 for h in bank.HSET}; example={h:0 for h in bank.HSET}
    hist=[]
    fingerprint={'schedule_sha':sch_sha,'registration':sha(OUT/'data/registration.json'),'script':sha(Path(__file__)),
                 'original':parent,'init':fp(model),'backend':sys.platform,'torch':str(torch.__version__),
                 'numpy':str(np.__version__),'plan':sha(HERE/'plan.md'),'source_dependencies':source_shas(),
                 'batch':B,'seed':seed,'family':a,'profile':prof}
    last=pp/'resume.pt'
    v=pp/f'dev-{limit}.json'
    if v.exists():
        r=read(v);check(sha(OUT/r['checkpoint'])==r['model_sha'],'prior completed state corrupt')
        print('already completed',a,prof,seed,limit,flush=True)
        return
    if last.exists():
        v0=torch.load(last,map_location='cpu',weights_only=True)
        check(v0['fingerprint']==fingerprint,'resume changed environment/data/model config')
        stepn,cpu,wall,calls,example,hist=(v0[z] for z in ('opt_updates','cpu_s','wall_s','module_calls','examples','history'))
        check(stepn<=limit and stepn%12==0,'bad stage on resume')
        model.load_state_dict(v0['model'])
        check(fp(model)==v0['weights_fingerprint'],'weight corruption on resume')
        torch.random.set_rng_state(v0['rng'])
        opt.load_state_dict(v0['adam'])
        if a!='strm':inner(model).load_explore_state_dict(v0['sxm'])
        print('restored',a,prof,seed,stepn,cpu,flush=True)
        if stepn in STAGES and not (pp/f'dev-{stepn}.json').exists():
            cp=pp/f'{stepn}.pt'
            if not cp.is_file():save(cp,{'model':model.state_dict(),'fingerprint':fingerprint,'step':stepn})
            stagegrade(model,a,prof,seed,dev,pp,stepn,cp,hist[-1])
    else:
        if not (pp/'admission.json').exists():
            put(pp/'admission.json',dict(fingerprint=fingerprint,pid=os.getpid(),start_utc=str(datetime.datetime.now(datetime.timezone.utc)),
                                        allocated_torch_threads=torch.get_num_threads(),optimizer='AdamW',one_native_segment=True))
    for ix0 in range(stepn,limit):
        h,ix,ver,cap=sch[ix0];d=data[h]
        k,g=train_config(a,prof,h,cap);n=2*h+1
        q=tensors(d['A'][ix],d['b'][ix,ver],d['known'][ix],'train')
        ans=torch.from_numpy(d['truth'][ix,ver].copy()).long()
        # One source segment from a fresh carry. K, grading and learning rate fixed by the train tape before seeing labels.
        setsteps(model,a,prof,n,k,g)
        if a=='strm':net.TRAIN_STEPS['strm']=k
        model.train()
        step=ix0+1
        rate=min(step/12,1.)*(.30+.70*(1+math.cos(math.pi*max(step-12,0)/(HOLDMAX-12)))/2)
        opt.param_groups[0]['lr']=SOURCE_LR[a]*.6*rate
        check(not model.training or torch.get_num_threads()==1,'not a single compute lane')
        pulse=clock()
        opt.zero_grad(set_to_none=True)
        val=model.loss(q.batch(torch.arange(B)),ans)
        check(bool(torch.isfinite(val)),f'nonfinite training loss at {step}')
        val.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        after=clock();cpu+=after['cpu']-pulse['cpu'];wall+=after['wall']-pulse['wall']
        calls[h]+=k*(1 if a=='strm' else 2)
        example[h]+=B
        if step%12==0:
            checks={h:example[h] for h in bank.HSET}
            check(set(checks.values())=={step//3*B},'unequal length draw counter')
            rec={'opt_updates':step,'cpu_s':cpu,'wall_s':wall,'module_calls':calls.copy(),'examples':example.copy(),
                 'model_examples_times_rec_microsteps':sum(train_config(a,prof,h0,k0)[0]*B*(1 if a=='strm' else 3) for h0,_,_,k0 in sch[:step]),
                 'checkpoint_last_loss':float(val.detach()),'grad_norm_uncapped':float(grad),
                 'rss_peak_bytes':rss(),'learning_rate':opt.param_groups[0]['lr'],'model_fingerprint':fp(model)}
            hist.append(rec)
            save(last,rec|{'fingerprint':fingerprint,'history':hist,'weights_fingerprint':rec['model_fingerprint'],
                   'model':model.state_dict(),'adam':opt.state_dict(),'rng':torch.random.get_rng_state(),
                   'sxm':None if a=='strm' else inner(model).explore_state_dict()})
            put(pp/'progress.json',rec|{'resume_sha':sha(last)})
            print('fit',a,prof,seed,step,round(cpu,4),round(rec['checkpoint_last_loss'],5),checks,flush=True)
            checkhost(pp)
            if step in STAGES:
                cp=pp/f'{step}.pt'
                save(cp,{'model':model.state_dict(),'fingerprint':fingerprint,'step':step})
                stagegrade(model,a,prof,seed,dev,pp,step,cp,rec)
def source_shas():
    paths=[
        Path(net.__file__),Path(arms.__file__),Path(context.__file__),
        ROOT/'ebrbench/models.py',ROOT/'ebrbench/vendor.py',ROOT/'ebrbench/tasks.py',
        ROOT/'experiments/S05/ebr/models/energy.py',ROOT/'experiments/S05/ebr/models/losses.py',
        ROOT/'experiments/S05/ebr/models/attention.py',ROOT/'experiments/S05/ebr/models/layers.py',
        ROOT/'experiments/S05/ebr/config/arch/ebr.yaml']
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def preflight():
    """Exact narrow train loss+every gradient+AdamW step; wider mixed derivative and true negative self-test."""
    p=OUT/'preflight.json'; adjud={}
    H=6;n=16
    row=bank.validate(H,bank.make(H,4,311195,set(),n=n),4,allow_padding=True)
    y=torch.from_numpy(row['truth'][:,0].copy()).long()
    bar={}
    for a in MODELS:
        def update(wide):
            torch.manual_seed(11086)
            m,w=init_actor(a,11)
            if wide: setsteps(m,a,'reach',n,8 if a=='strm' else 6,4 if a=='strm' else 3)
            opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01)
            rng=torch.random.get_rng_state().clone()
            args=(row['A'],row['b'][:,0],row['known'])
            original=net.graph_tensors(dict(A=args[0],b=args[1],known=args[2]),'train')
            g=tensors(*args,'train')
            check(torch.equal(g.features,original.features) and torch.equal(g.pins,original.pins),'input width port changed H6 features/pins')
            with (patch.object(net,'unpack',unpack) if wide else patch.object(net,'unpack',net.unpack)),(
                   patch.object(net.RawRows,'bind',bind) if wide else patch.object(net.RawRows,'bind',net.RawRows.bind)):
                loss=m.loss((g if wide else original).batch(torch.arange(len(y))),y)
                loss.backward()
                z={k:v.grad.clone() for k,v in m.named_parameters() if v.grad is not None}
                check(len(z)>0 and all(bool(torch.isfinite(d).all()) for d in z.values()),'no real second-order optimization')
                opt.step()
            return dict(loss=float(loss.detach()),grads=z,weights=fp(m),rng_start=rng,rng_end=torch.random.get_rng_state())
        base,after=update(False),update(True)
        check(base['loss']==after['loss'] and base['weights']==after['weights'] and base['grads'].keys()==after['grads'].keys() and
              all(torch.equal(v,after['grads'][name]) for name,v in base['grads'].items()) and
              torch.equal(base['rng_start'],after['rng_start']) and torch.equal(base['rng_end'],after['rng_end']),
              'native H6 loss/AdamW/RNG parity failed')
        adjud[a]={'old_training_loss':base['loss'],'gradient_tensors':len(base['grads']),'weights_after_AdamW':base['weights']}
        t=clock()
        with patch.object(net,'unpack',unpack),patch.object(net.RawRows,'bind',bind):
            w,_=init_actor(a,11)
            H=64; wide=bank.make(H,2,321116,set())
            xx=tensors(wide['A'],wide['b'][:,0],wide['known'],'train')
            yy=torch.from_numpy(wide['truth'][:,0].copy()).long()
            if a=='strm':net.TRAIN_STEPS[a]=10
            setsteps(w,a,'credit',2*H+1,10,8)
            loss=w.loss(xx.batch(torch.arange(2)),yy)
            loss.backward()
            j={name:float(v.grad.abs().max()) for name,v in w.named_parameters() if v.grad is not None}
            check(sum(j.values())>0 and all(math.isfinite(v) for v in j.values()),'wide optimizer would receive no valid gradient')
            bar[a]={'n':129,'steps':10,'graded':8,'seconds_cpu':clock()['cpu']-t['cpu'],'gradient_maxima':j}
    # Independent negative control: every first-RHS edited label viewed against the unedited constraints must fail exactly the root row.
    D=bank.make(12,9,119,set()); q=np.repeat(D['truth'][:,0,None,None,:],2,axis=1).astype(np.uint8)
    fail=grading(D,q,12)
    check(fail['both_whole']==[0] and fail['both_far']==[0] and fail['total_exact_views']==[9],'intentional paired mismatch must fail')
    r={'same_source_H6_loss_grad_rng_optimizer_identity':adjud,'wide_actual_nonzero_gradient_proof':bar,
       'tied_flags':stack_info(),'negative_pair_control':fail,'source':source_shas(),'script':sha(Path(__file__))}
    put(p,r);print('qualification passed',sha(p),bar,flush=True)
def stack_info():
    return dict(platform=sys.platform,torch=str(torch.__version__),numpy=str(np.__version__),python=sys.version,threads=torch.get_num_threads())
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('mode',choices=('inventory','preflight','fit'))
    arg.add_argument('--actor',choices=MODELS)
    arg.add_argument('--profile',choices=PROFILES)
    arg.add_argument('--seed',type=int)
    arg.add_argument('--until',type=int)
    x=arg.parse_args()
    torch.set_num_threads(1)
    if x.mode=='inventory':
        actor_inventory()
    elif x.mode=='preflight':
        preflight()
    else:
        check(read(OUT/'preflight.json')['script']==sha(Path(__file__)),'same-code preflight required')
        with patch.object(net,'unpack',unpack),patch.object(net.RawRows,'bind',bind):
            fit_job(x.actor,x.profile,x.seed,x.until)
if __name__=='__main__':main()
