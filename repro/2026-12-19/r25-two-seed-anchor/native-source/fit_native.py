"""E10 graph operators, fresh parameters, mixed true m shapes; only registered TRAIN is openable."""
import argparse, contextlib, fcntl, hashlib, inspect, json, math, os, re, sys, time
from itertools import product
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'artifacts/R25-mixed-random-scratch'
R0=ROOT/'experiments/R20'
W=ROOT.parent
sys.path[:0]=[str(ROOT),*(str(ROOT/'experiments'/x) for x in ('R20','L19','E18'))]
import train as t
import r20_fit as r
import r20_pair_domain as p
from bench_bank import check,read,sha,put

ACTORS=('strm','attention','pairs')
TAPES={'short':(16,22),'long':(28,36)}
SHAPES={12:(18,21,24),24:(36,42,48)}
SEEDS=(11,29,53,71)
N=81
B=8
STAGES=(160,320,640,1280,2560)
SAVE=16

def canon(obj):
    return json.loads(json.dumps(obj,sort_keys=True,allow_nan=False))

def raw_sha(a):
    w=np.ascontiguousarray(a)
    return hashlib.sha256(w.tobytes()).hexdigest()

def parameter_digest(m):
    h=hashlib.sha256()
    for k,v in m.named_parameters():
        h.update(k.encode());h.update(v.detach().numpy().tobytes())
    return h.hexdigest()

def code_sources():
    items=(HERE/'PRELOCK.md',Path(__file__),Path(t.__file__),Path(t.net.__file__),Path(t.arms.__file__),
           Path(t.context.__file__),Path(p.__file__),Path(r.__file__),Path(r.f.ramp.__file__))
    return {str(x.relative_to(ROOT)):sha(x) for x in items}

def exact_constructor():
    src=inspect.getsource(t.init_actor)
    marks=('    torch.manual_seed(s)\n','    dto=torch.load(','    if profile==\'alternate\' and not frozen:\n',
           "    return m,v['sha']\n")
    check(all(src.count(x)==1 for x in marks),'frozen E18 constructor anchor drift')
    a,b,c,d=tuple(src.index(x) for x in marks)
    check(a<b<c<d,'invalid constructor boundaries')
    body='def from_scratch(a,s,profile,frozen=False):\n'+src[a:b]+src[c:d]+'    return m\n'
    check(not any(x in body for x in ('torch.load','inventory','open(')),'illegal checkpoint reference')
    ns=dict(t.__dict__)
    exec(compile(body,str(t.__file__)+':literal constructor excluding learned state', 'exec'),ns)
    return ns['from_scratch'],hashlib.sha256(body.encode()).hexdigest()

CONSTRUCTOR,INIT_SHA=exact_constructor()

def fresh(a,seed,recipe):
    with patch.object(torch,"load",side_effect=RuntimeError("weights cannot be loaded during fresh construction")):
        m=CONSTRUCTOR(a,seed,'alternate' if a=='attention' and recipe['attn_scale']=='anchored' else 'reach')
        if a=='pairs':p.bind_model(m)
    check(all(torch.isfinite(x).all() for x in m.state_dict().values()),'nonfinite starting weights')
    o=torch.optim.AdamW(m.parameters(),lr=t.SOURCE_LR[a]*recipe['lr_mult'],weight_decay=.01)
    check(not o.state_dict()['state'],'new optimizer must have empty state')
    r.prime(m,a)
    return m,o

def recipe(a,lr,attn,g):
    check(a in ACTORS and lr in ('0.25','1.0'),'unregistered optimizer scale')
    check(attn in ('native','anchored') and (a=='attention' or attn=='anchored'),'invalid architecture-specific scale')
    check(g==8 or (a=='attention' and g in (12,16)),'not the registered credit menu')
    return {'lr_mult':float(lr),'attn_scale':attn,'gradient_steps':g,'start_source':'fresh from pinned actor constructor',
            'SXM_in_train':None if a=='strm' else 2,'EBR_direct_aux_labels':None if a=='strm' else 3}

def host(leaf:Path,guard_file:Path):
    check(not (OUT/'PAUSE').exists() and not (leaf/'PAUSE').exists(),'explicit owned pause')
    d=read(guard_file)
    check(d['scope']=='R25' and int(d['w_required'])>=3*(1<<30) and int(d['tmp_required'])>=(4096+35)*(1<<20),
          'not the approved managed reserve')
    def space(path):
        q=os.statvfs(path);return q.f_frsize*q.f_bavail
    check(space(W)>=int(d['w_required']) and space('/tmp')>=int(d['tmp_required']),'current backing reserve clipped')
    used={}
    for path in OUT.rglob('*'):
        try:
            if path.is_file() and not path.is_symlink():
                x=path.stat(); used[(x.st_dev,x.st_ino)]=512*x.st_blocks
        except FileNotFoundError:
            pass
    check(sum(used.values())<=int(d['r25_peak_bytes'])-2*(1<<20),'R25 bounded private output budget')

def data(path,n):
    spec=read(path/'registration.json')
    result={}
    for m in SHAPES[n]:
        k=f'n{n}-m{m}'
        lock=spec['roles']['train'][k]
        f=path/lock['filename']
        check(f.parent.resolve()==path.resolve() and f.name.startswith('train-') and sha(f)==lock['sha'],'TRAIN role mismatch')
        with np.load(f,allow_pickle=False) as z:
            fields=('A','b','truth','known','active','ids')
            check(all(q in z.files for q in fields),'unregistered native input wiring')
            x={q:z[q] for q in fields}
        Q=len(x['A']); A,b,Y,P,R=x['A'],x['b'],x['truth'],x['known'],x['active']
        check(A.shape==(Q,m,N) and b.shape==(Q,m) and Y.shape==(Q,N) and P.shape==(Q,3,N) and R.shape==(Q,N)
              and all(q.dtype==np.uint8 for q in (A,b,Y)) and P.dtype==np.int8 and R.dtype==bool
              and (A.sum(2)==3).all() and (R.sum(1)==n).all() and len(set(x['ids']))==Q and Q>=1024,'TRAIN shape/dtype')
        check(not (A.astype(bool)&~R[:,None]).any() and np.isin(b,[0,1]).all() and np.isin(Y,[0,1]).all()
              and np.isin(P,[-1,0,1]).all() and np.array_equal(((A*Y[:,None,:]).sum(2)&1),b)
              and ((P<0)|(P==Y[:,None,:])).all() and (P[~np.broadcast_to(R[:,None],P.shape)]>=0).all()
              and (((P>=0)&R[:,None]).sum(2)==np.asarray([0,n//3,2*n//3])).all(),
              'invalid/misaligned literal geometry, truth or view')
        result[m]=x
    return result,sha(path/'registration.json')

def draw(seed,n,kind,x):
    rows=np.random.default_rng(np.random.SeedSequence([seed,n,65082198]))
    tri=np.random.default_rng(np.random.SeedSequence([seed,n,65082199]))
    visibility=np.random.default_rng(np.random.SeedSequence([seed,n,65082200]))
    depths=np.random.default_rng(np.random.SeedSequence([seed,n,65082201]))
    z0=np.random.default_rng(np.random.SeedSequence([seed,n,65082202]))
    a,b,c=SHAPES[n]
    ms=np.concatenate([tri.permutation([a,b,c,c,c]) for _ in range(STAGES[-1]//5)])
    vs=np.concatenate([visibility.permutation([0]*10+[1]*7+[2]*3) for _ in range(STAGES[-1]*B//20)])
    lo,hi=TAPES[kind]
    ix=[rows.choice(len(x[int(m)]['A']),B,replace=False) for m in ms]
    kk=depths.integers(lo,hi+1,size=len(ms))
    rng=z0.integers(1<<63,size=len(ms))
    tape=[(int(m),idx,vi,int(k),int(s)) for m,idx,vi,k,s in zip(ms,ix,vs.reshape(-1,B),kk,rng,strict=True)]
    buf=b''.join(np.asarray((m,*ix,*v,k,r),dtype='<i8').tobytes() for m,ix,v,k,r in tape)
    check(len(tape)==STAGES[-1] and np.array_equal(np.bincount(vs,minlength=3)*20,[10*len(vs),7*len(vs),3*len(vs)]),
          'draw mix moved')
    return tape,hashlib.sha256(buf).hexdigest()

def native_step(model,opt,a,bank,row,j,shape_recipe,trace=False):
    m,u,v,k,seed=row
    x=bank[m]
    inp=t.tensors(x['A'][u],x['b'][u],x['known'][u,v],'train').batch(torch.arange(B))
    y=torch.from_numpy(x['truth'][u].copy()).long()
    g=shape_recipe['gradient_steps']
    torch.manual_seed(seed)
    t.net.TRAIN_STEPS['strm']=k
    t.setsteps(model,a,'credit',N,k,g)
    rate=min((j+1)/24,1.)*(.25+.75*(1+math.cos(math.pi*max(j+1-24,0)/(STAGES[-1]-24)))/2)
    opt.param_groups[0]['lr']=t.SOURCE_LR[a]*shape_recipe['lr_mult']*rate
    model.train()
    obj=model.block if a=='strm' else t.inner(model).level
    calls=[]
    def visit(_,x,out):calls.append((len(x[0]),bool(torch.is_grad_enabled())))
    hook=obj.register_forward_hook(visit) if trace else None
    t0=time.process_time();w0=time.perf_counter()
    opt.zero_grad(set_to_none=True)
    try:
        loss=model.loss(inp,y)
        check(bool(torch.isfinite(loss)),'nonfinite objective')
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    finally:
        if hook is not None:hook.remove()
    cpu=time.process_time()-t0; wall=time.perf_counter()-w0
    if trace:
        expected=[(B,False)]*(k-g)+[(B,True)]*g
        if a!='strm':expected=[(2*B,False)]*k+expected
        check(calls==expected,'unexpected actual source update/gradient schedule')
    return {'loss':float(loss.detach()),'grad_norm':float(grad),'optimizer_cpu_s':cpu,'optimizer_wall_s':wall,
            'labels_seen':int((inp.pins<0).sum()),'physical_updates':k*B*(1 if a=='strm' else 3),
            'actual_module_invocations':k*(1 if a=='strm' else 2),'hook_trace':calls,'m':m,'K':k}

def dummy():
    g=np.random.default_rng(952704)
    result={}
    for n,ms in SHAPES.items():
      for m in ms:
        q=24; A=np.zeros((q,m,N),np.uint8); active=np.zeros((q,N),bool); P=np.zeros((q,3,N),np.int8)
        Y=g.integers(0,2,(q,N),dtype=np.uint8)
        for j in range(q):
            sides=g.choice(N,n,replace=False); active[j,sides]=True
            for k in range(m):
                A[j,k,g.choice(sides,3,replace=False)]=1
            P[j]=Y[j]; P[j,:,sides]=-1
            for v,j0 in enumerate((0,n//3,2*n//3)):
                P[j,v,sides[:j0]]=Y[j,sides[:j0]]
        result[m]={'A':A,'b':((A*Y[:,None]).sum(2)&1).astype(np.uint8),'known':P,'truth':Y,'active':active}
    return result

def unit():
    x=dummy()
    result={}
    for a in ACTORS:
        rr=recipe(a,'0.25','anchored',8)
        model,opt=fresh(a,71,rr)
        clone,_=fresh(a,71,rr)
        check(parameter_digest(model)==parameter_digest(clone),'fresh initialization drift')
        calls={}
        for i,m in enumerate((18,21,24,36,42,48)):
            u=np.arange(B);v=(np.arange(B)+i)%3
            row=(m,u,v,18+i%4,381037+i)
            mm,oo=fresh(a,71,rr)
            q=native_step(mm,oo,a,x,row,0,rr,True)
            check(q['grad_norm']>0 and q['labels_seen']>0,'unprobed actual gradients')
            calls[str(m)]={k:v for k,v in q.items()if k!='hook_trace'}
        qa=(21,np.arange(B),np.arange(B)%3,18,531871)
        qb=(48,np.arange(B),np.arange(B)%3,22,534131)
        native_step(model,opt,a,x,qa,0,rr)
        # Portable serialization round-trip in memory; no foreign Windows, resume state changes or weights.
        import io
        memory=io.BytesIO();torch.save(r.snap(model,opt,a),memory);memory.seek(0)
        state=torch.load(memory,map_location='cpu',weights_only=True)
        clone,other=fresh(a,71,rr); r.restore(clone,other,a,state)
        q0=native_step(model,opt,a,x,qb,1,rr)
        q1=native_step(clone,other,a,x,qb,1,rr)
        check(q0['loss']==q1['loss'] and q0['grad_norm']==q1['grad_norm'] and r.same(r.snap(model,opt,a),r.snap(clone,other,a)),
              'varying actual n/m across an Adam/SXM restore was not exact')
        result[a]={'allsix_toy_shapes':calls,'restore_with_changed_m_exact':True,'fresh_parent':None,'touched_actual_data':False}
        print('R25 native real update across six shapes',a,round(sum(v['optimizer_cpu_s']for v in calls.values()),3),flush=True)
    out=OUT/f'physical-unit-{sys.platform}.json'
    body={'source':code_sources(),'host':t.stack_info(),'restore_and_shapes':result,'constructor_sha':INIT_SHA}
    OUT.mkdir(exist_ok=True,parents=True)
    check(not out.exists(),'same already qualified fixture not overwritten')
    put(out,body);print('UNIT SEALED',sha(out),flush=True)

def fit(a,n,kind,seed,rr,dose,datapath,guard_file):
    check(n in SHAPES and kind in TAPES and seed in SEEDS and dose in STAGES,'unregistered physical fit')
    unit=OUT/f'physical-unit-{sys.platform}.json'
    pre=read(unit)
    check(pre['source']==code_sources() and pre['host']==t.stack_info() and pre['constructor_sha']==INIT_SHA,'source/runtime changed after unit')
    tag=f'{a}-n{n}-{kind}-s{seed}-lr{rr["lr_mult"]}-{rr["attn_scale"]}-g{rr["gradient_steps"]}'
    dest=OUT/'fits'/tag;dest.mkdir(parents=True,exist_ok=True)
    with (dest/'lease').open('a')as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        host(dest,guard_file)
        banks,data_seal=data(datapath,n)
        tape,draw_seal=draw(seed,n,kind,banks)
        model,opt=fresh(a,seed,rr)
        mf=canon(dict(actor=a,n=n,ambient=N,m_choices=SHAPES[n],tape=kind,seed=seed,recipe=rr,
           stage_schedule=STAGES,init_sha=t.fp(model),params_sha=parameter_digest(model),source=code_sources(),
           data_sha=data_seal,tape_sha=draw_seal,qualification_sha=sha(unit),host=t.stack_info(),
           steps_max=STAGES[-1],labels_role='train only',parent_sha=None,batch_size=B))
        completion=dest/f'stage-{dose}.json'; snap=dest/'resume.pt'
        if completion.exists():
            q=read(completion)
            check(q['manifest']==mf and q['weights']==sha(dest/f'{dose}.pt'),'saved stage changed')
            print('already committed no duplicate',tag,dose,flush=True);return
        step0=0; report=[]; receipt=None
        cols=('optimizer_cpu_s','optimizer_wall_s','labels_seen','physical_updates','actual_module_invocations')
        counts=dict.fromkeys(cols,0); neqs={str(m):0 for m in SHAPES[n]}; views={str(v):0 for v in range(3)};first=None
        if snap.exists():
            recovered=torch.load(snap,map_location='cpu',weights_only=True)
            check(recovered['manifest']==mf,'source/backend/draw/recipe mismatch on exact resume')
            r.restore(model,opt,a,recovered)
            step0=recovered['steps']; report=recovered['history']; first=recovered['first_update']
            check(0<step0<=dose and step0%SAVE==0 and t.fp(model)==recovered['current_sha'],'resume age or hash')
            counts=recovered['counts']; neqs=recovered['clause_hist']; views=recovered['view_hist']
        else:
            put(dest/'admission.json',dict(manifest=mf,pid=os.getpid(),start_epoch=time.time(),guard_sha=sha(guard_file)))
        def record(stage):
            leaf=dest/f'{stage}.pt'
            if not leaf.exists():t.save(leaf,dict(state=model.state_dict(),manifest=mf,steps=stage,state_sha=t.fp(model)))
            m=dict(manifest=mf,weights=sha(leaf),last_update=report[-1],first_update=first,steps=stage)
            out=dest/f'stage-{stage}.json'
            if out.exists():check(read(out)==m,'existing stage evidence disagreement')
            else:put(out,m)
        if step0 in STAGES and not (dest/f'stage-{step0}.json').exists():record(step0)
        for j in range(step0,dose):
            row=tape[j]
            now=native_step(model,opt,a,banks,row,j,rr,not j)
            if j==0:first=now
            for k in cols: counts[k]+=now[k]
            neqs[str(row[0])]+=B
            for v in row[2]:views[str(v)]+=1
            k=j+1
            if k%SAVE==0:
                q=dict(now|counts,steps=k,formulas=k*B,clause_hist=neqs.copy(),view_hist=views.copy(),current_sha=t.fp(model))
                report.append(q)
                obj=r.snap(model,opt,a)|dict(manifest=mf,steps=k,history=report,first_update=first,
                    counts=counts,clause_hist=neqs,view_hist=views,current_sha=q['current_sha'])
                t.save(snap,obj)
                put(dest/'progress.json',q|dict(resume_sha=sha(snap)))
                if k in STAGES:record(k)
                host(dest,guard_file)
                if k%64==0 or k==dose:print(tag,k,round(q['optimizer_cpu_s'],2),round(q['loss'],4),flush=True)
        print('physical stage sealed',tag,dose,sha(completion),flush=True)

def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('mode',choices=('unit','fit'))
    q.add_argument('--actor',choices=ACTORS);q.add_argument('--n',type=int,choices=SHAPES);q.add_argument('--K',choices=TAPES)
    q.add_argument('--seed',type=int,choices=SEEDS);q.add_argument('--dose',type=int,choices=STAGES)
    q.add_argument('--lr',choices=('0.25','1.0'),default='0.25');q.add_argument('--attn-scale',choices=('native','anchored'),default='anchored')
    q.add_argument('--credit',type=int,choices=(8,12,16),default=8)
    q.add_argument('--data',type=Path);q.add_argument('--guard',type=Path)
    z=q.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with contextlib.ExitStack() as e:
        e.enter_context(patch.object(t.net,'unpack',t.unpack));e.enter_context(patch.object(t.net.RawRows,'bind',t.bind))
        if z.mode=='unit':unit()
        else:
            shape=recipe(z.actor,z.lr,z.attn_scale,z.credit)
            check(bool(z.data and z.guard),'explicit data and approved resources')
            fit(z.actor,z.n,z.K,z.seed,shape,z.dose,z.data.resolve(),z.guard.resolve())

if __name__=='__main__':main()
