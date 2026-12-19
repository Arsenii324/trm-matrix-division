"""E11 archived state recurrence extended on the original Mac backend.
No training, fresh corpus generation, or recombination of different starts.
"""
from pathlib import Path
import os,json,time,subprocess,re,shutil,fcntl,hashlib
import probe as b
from probe import e,fit,net,np,torch,read,sha,put,SEEDS,ROOT,graph_tensors
OUT=b.OUT/'extension64'; old=b.OUT/'bank.npz'; protocol=Path(__file__).with_name('extended-64-prelock.md')
PRECAP=tuple(b.CAPS); CAP=(*PRECAP,48,64); ARM=('strm','attention','pairs')
F38=ROOT/'artifacts/REG1/horizon-training-exposure-F38/confirm-position-age/observations/independent-cold-proof.json'
KORIG='d8e06b8b496c252686c80d0c9f0e2de8ec080b5da89ab9d0b5df7fb88e6553e5'
def guard(cpu=True):
    assert not any((p/'PAUSE').exists() for p in (OUT,b.OUT,ROOT/'artifacts/REG1'))
    free=shutil.disk_usage(ROOT).free
    assert free>4*(1<<30)+96*(1<<20)
    if not cpu:return dict(workspace_free_bytes=free)
    o=subprocess.check_output(['/usr/bin/top','-l','2','-s','1','-n','0'],text=True,timeout=8)
    rate=[float(x) for x in re.findall(r'([\d.]+)% idle',o)]
    p=subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True,timeout=8)
    m=int(re.search(r'System-wide memory free percentage:\s*(\d+)',p).group(1))
    therm=subprocess.check_output(['/usr/bin/pmset','-g','therm'],text=True,timeout=8)
    assert len(rate)==2 and rate[-1]>=22 and m>=24 and 'CPU_Speed_Limit' not in therm
    return dict(idle_samples=rate,memory_free_pct=m,thermal=therm.strip(),workspace_free_bytes=free)

@torch.no_grad()
def track(m,name,x,s,alpha):
    m.eval();margins=[]; bcpu=np.zeros(64,float); starts=[]
    begin_wall=time.monotonic(); begin_cpu=time.process_time(); since=begin_wall
    for j,ix in enumerate(torch.arange(len(x.pins)).split(64)):
        batch=x.batch(ix);trace=[];ticks=[]
        if name=='strm':
            layer=m.block
            def keep(mod,args,result):
                zz=result[0];z=trace[-1] if trace else m.start.expand_as(zz)
                trace.append(z+m.rates[None,None]*(zz-z))
            execute=lambda:m(batch,64)[0]
            decode=lambda z:m.read(net.vendor.rms_norm(z[...,m.width//2:],1e-5))
        else:
            inner=m.head.model.inner
            tok=inner.embed_tokens.bind(batch)
            gen=torch.Generator().manual_seed(fit.step_rng(s,j))
            z0=torch.randn((len(tok),16,32),generator=gen)
            starts.append(hashlib.sha256(z0.numpy().tobytes()).hexdigest())
            plan=net.vendor.SegmentPlan(cycles=64,noise_scale=z0.new_tensor(0.),step_size=z0.new_tensor(alpha))
            layer=inner.level
            def keep(mod,args,result):trace.append(result)
            execute=lambda:inner.rollout(z0,{'inputs':tok},plan,noise=[torch.zeros_like(z0)]*64)[1]
            decode=inner.decode
        def start(mod,args):ticks.append(time.process_time())
        def finish(mod,args,v):bcpu[len(trace)-1]+=time.process_time()-ticks.pop()
        with layer.register_forward_pre_hook(start),layer.register_forward_hook(keep),layer.register_forward_hook(finish):
            final=execute()
        assert len(trace)==64 and not ticks
        logits=torch.stack([decode(trace[t-1]) for t in CAP],1)
        assert torch.equal(final,logits[:,-1]) and torch.isfinite(logits).all()
        margins.append((logits[...,1]-logits[...,0]).numpy())
        if time.monotonic()-since>45:guard();since=time.monotonic()
    return np.concatenate(margins),dict(wall=time.monotonic()-begin_wall,cpu=time.process_time()-begin_cpu,
       measured_CPU_time_in_level_or_block={str(t):float(bcpu[:t].sum()) for t in CAP},
       actual_module_calls=int(np.ceil(len(x.pins)/64))*64,native_starts=starts)

def verify_fixed(name,s):
    p=b.OUT/f'{name}-{s}.npz';r=read(p.with_suffix('.json'))
    assert sha(p)==r['raw'] and sha(old)==r['bank']==KORIG and tuple(r['caps'])==PRECAP
    assert all(sha(ROOT/k)==v for k,v in r['source'].items())
    assert read(ROOT/'artifacts/E10/comparison/lock.json')[f'{name}-{s}']['weights']==r['checkpoint']
    return r,p

def one(name,s,data,master):
    f=OUT/f'{name}-{s}.npz';u=f.with_suffix('.json')
    oldr,oldp=verify_fixed(name,s)
    if u.exists():
        p=read(u);assert p['raw']==sha(f) and p['plan']==master and p['weights']==oldr['checkpoint']
        return sha(u)
    assert not f.exists(),'unsealed prior raw extension, preserve it for explicit exact recovery'
    model,alpha,_,meta=b.checkpoint(name,s)
    assert meta['weights']==oldr['checkpoint']
    both=[];tim=[]
    for j in (0,1):
        inputs=graph_tensors(dict(A=data['A'],known=data['known'],b=data['b'][:,j]),'test')
        z,timeobs=track(model,name,inputs,s,alpha)
        # One ordinary recorded R8 check, outside the measured nested trajectory.
        n=64; probe_in=graph_tensors(dict(A=data['A'][:n],known=data['known'][:n],b=data['b'][:n,j]),'test')
        t=fit.inference(model,'strm' if name=='strm' else 'ebr',probe_in,s,8,alpha,1)['bits'][:,0]
        assert np.array_equal(t,np.where(data['known'][:n]<0,z[:n,7]>0,data['known'][:n]))
        both.append(z);tim.append(timeobs)
    if name!='strm':assert tim[0]['native_starts']==tim[1]['native_starts']
    r=np.stack(both,1)
    with np.load(oldp,allow_pickle=False) as t:
        assert np.array_equal(t['ids'],data['ids'])
        before=t['margin']; assert before.shape==r[:,:,:len(PRECAP)].shape
        same=r[:,:,:len(PRECAP)]==before
        if not same.all():
            print('recorded E11 lower raw mismatch; no grade', name,s,'positions',np.argwhere(~same)[:5].tolist(),
                  'max abs delta',float(np.abs(r[:,:,:len(PRECAP)]-before).max()),flush=True)
            raise RuntimeError('lower checkpoints do not reproduce on same intended backend')
    e.npz(f,margin=r,ids=data['ids'])
    put(u,dict(raw=sha(f),plan=master,weights=meta['weights'],same_archived_lower_raw_values=int(np.prod(before.shape)),
       all_original_margins_exact=True,existing_source_receipt=sha(oldp.with_suffix('.json')),time=tim,actual_new_horizon=64))
    print('exact E11 replay through64',name,s,'old values',before.size,'physical calls',sum(x['actual_module_calls'] for x in tim),
       'native cpu',round(sum(x['cpu'] for x in tim),3),flush=True)
    guard(False)
    return sha(u)

def main():
    torch.set_num_threads(1)
    assert F38.is_file() and read(F38)['all_archived_counts_equal_independent_scalar'],'do not overlap or substitute F38'
    assert sha(b.OUT/'effects.json')=='0340fd45b6daa5aa8ee5355c6e1c0c83128cbf7f57c7167ac7b44ebee2d5ac53'
    assert sha(old)==KORIG
    OUT.mkdir(exist_ok=True,mode=0o700)
    p=OUT/'plan.json';end=OUT/'complete.json'; host=guard(True)
    with (OUT/'serial.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not end.exists(),'already sealed original extension, do not duplicate'
        reg={f'{a}-{s}':sha(verify_fixed(a,s)[1]) for a in ARM for s in SEEDS}
        sd=dict(bank=sha(old),protocol=sha(protocol),code=sha(Path(__file__)),existing_margins=reg,
                fixed_input_both_edit_words=True,seeds=list(SEEDS),arms=list(ARM),archived_caps=list(PRECAP),actual_caps=list(CAP))
        if p.exists():assert read(p)==sd
        else:put(p,sd)
        with np.load(old,allow_pickle=False) as d:data=dict(d)
        assert np.unique(data['ids']).size==2560 and tuple(np.bincount(data['group']))==(512,512,256)
        done={}
        for s in SEEDS:
            for a in ARM:
                done[f'{a}-{s}']=one(a,s,data,sha(p))
        put(end,dict(plan=sha(p),exact_records=done,original_bank=sha(old),physical_admission=host,
            no_retraining=True,original_caps_and_all_method_margin_bytes_reproduced=True,score_still_requires_independent_grade=True))
        print('E11 extended physical archive sealed',sha(end),flush=True)

if __name__=='__main__':main()
