"""Frozen native E11 models only; seed-sharded real Mac inference, no decoder training."""
from pathlib import Path
import fcntl, json, os, re, subprocess, sys, time
import extended_64 as x
from extended_64 import b, np, torch, sha, read, put, ROOT

D=b.OUT/'length-matched'; R=D/'observations'
BANK=D/'bank.npz'; IN=D/'input-only.json'; PRE=Path(__file__).with_name('length-matched-prelock.md')
NAME=Path(__file__).resolve()
OLD64=b.OUT/'extension64'/'independent-cold-proof.json'
P=R/'plan.json'; END=R/'complete.json'
B_SHA='69e24d97702a96465e59d45e21785b044b0770348df987db1ea09f6c7d430d87'
IN_SHA='b1857bd47853878aa79420bb16fcdab0623c6a1f8fdcf20826792a9ced9c541b'
OLD_SHA='da4dae7f2d6d0b6ebda7ab4c3e6d4f7885321875b925bd1aafa0da22bcd0bcb2'

def fixed_plan():
    assert sha(BANK)==B_SHA and sha(IN)==IN_SHA and sha(OLD64)==OLD_SHA
    assert read(IN)['prelock_sha']==sha(PRE) and read(IN)['proof']['independent_degree_one_word_check_pass']
    sources=[NAME,Path(x.__file__).resolve(),Path(b.__file__).resolve(),Path(__file__).with_name('length_matched_inputs.py')]
    return dict(bank=B_SHA,input_receipt=IN_SHA,prelock=sha(PRE),previous_exact_R64=OLD_SHA,
       source={str(f.relative_to(ROOT)):sha(f) for f in sources},
       seeds=list(b.SEEDS),actors=list(x.ARM),actual_caps=list(x.CAP),
       weights={f'{a}-{s}':x.verify_fixed(a,s)[0]['checkpoint'] for s in b.SEEDS for a in x.ARM},
       three_views_within_seed_starts_equal=True,no_truth_as_model_input=True,
       launch_strategy='independent fixed seed groups, excludes same physical liaison lease; actor timing under reported load')

def keys():
    return tuple(f'{a}-{s}' for s in b.SEEDS for a in x.ARM)

def receipt(key):
    out=R/f'{key}.npz'; rec=out.with_suffix('.json')
    if not rec.exists():
        assert not out.exists(),f'Unsealed prior shard: preserve, require explicit reconciliation: {key}'
        return None
    d=read(rec); q=read(P)
    assert d['plan']==sha(P) and d['bank']==B_SHA and d['weights']==q['weights'][key] and d['raw']==sha(out)
    assert d['ordinary_single_R8_all_views_exact'] and all(t['actual_module_calls']==384 for t in d['three_views'])
    return sha(rec)

def physical(samples=4):
    rule=x.guard(False)
    assert not (D/'PAUSE').exists() and not (R/'PAUSE').exists()
    t=subprocess.check_output(['/usr/bin/top','-l',str(samples),'-s','1','-n','0'],text=True,timeout=samples+8)
    rates=list(map(float,re.findall(r'([\d.]+)% idle',t)))
    p=subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True,timeout=8)
    m=int(re.search(r'System-wide memory free percentage:\s*(\d+)',p).group(1))
    v=subprocess.check_output(['/usr/bin/pmset','-g','therm'],text=True,timeout=6)
    cpu_names=subprocess.check_output(['/bin/ps','-Ao','pid,ppid,ni,%cpu,comm'],text=True,timeout=5)
    nontrivial=[s.strip() for s in cpu_names.splitlines()[1:] if len(s.split())>4 and float(s.split()[3])>=10]
    assert len(rates)==samples
    return dict(sustained_idle_pct=rates[1:],memory_free_pct=m,thermal=v.strip(),
                active_CPU_processes_pid_ppid_nice_pct_comm=nontrivial,**rule)

def admission(o):
    idle=min(o['sustained_idle_pct']); m=o['memory_free_pct']; t=o['thermal']
    nominal=('CPU_Speed_Limit' not in t and 'Note: No thermal warning level has been recorded' in t)
    if not nominal or m<34 or idle<30:return 0
    return 3 if idle>=68 and m>=54 else (2 if idle>=54 and m>=45 else 1)

def model(seed):
    assert seed in b.SEEDS and read(P)==fixed_plan()
    torch.set_num_threads(1)
    with (R/f'seed-{seed}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Truth/ordering/groups are not even loaded by this process.
        with np.load(BANK,allow_pickle=False) as t:A,rhs,known,ids=(t[k] for k in ('A','b','known','ids'))
        assert (A.shape,rhs.shape,known.shape,ids.shape)==((384,20,16),(384,3,20),(384,3,16),(384,3))
        print('native fixed seed admitted',seed,'pid',os.getpid(),flush=True)
        for name in x.ARM:
            key=f'{name}-{seed}'
            if receipt(key):continue
            rule=x.guard(False)
            assert not (D/'PAUSE').exists() and not (R/'PAUSE').exists()
            mod,alpha,_,meta=b.checkpoint(name,seed)
            assert meta['weights']==read(P)['weights'][key]
            raw=[]; tim=[]
            for j in range(3):
                inputs=x.graph_tensors(dict(A=A,known=known[:,j],b=rhs[:,j]),'test')
                val,t=x.track(mod,name,inputs,seed,alpha)
                check=x.graph_tensors(dict(A=A[:64],known=known[:64,j],b=rhs[:64,j]),'test')
                ref=b.fit.inference(mod,'strm' if name=='strm' else 'ebr',check,seed,8,alpha,1)['bits'][:,0]
                assert np.array_equal(ref,np.where(known[:64,j]<0,val[:64,x.CAP.index(8)]>0,known[:64,j]))
                assert t['actual_module_calls']==384
                raw.append(val);tim.append(t)
            assert all(tim[0]['native_starts']==k['native_starts'] for k in tim)
            r=np.stack(raw,1)
            assert r.shape==(384,3,len(x.CAP),16) and np.isfinite(r).all()
            out=R/f'{key}.npz';b.e.npz(out,margin=r,ids=ids)
            put(out.with_suffix('.json'),dict(raw=sha(out),plan=sha(P),bank=B_SHA,weights=meta['weights'],
               three_views=tim,actual_max_horizon=64,pid=os.getpid(),host_before=rule,
               ordinary_single_R8_all_views_exact=True,common_random_start=True,
               zero_margins=int((r==0).sum()),step_size=float(alpha)))
            print(key,'CPU',round(sum(t['cpu'] for t in tim),3),
                 'wall',round(sum(t['wall'] for t in tim),3),'calls',sum(t['actual_module_calls'] for t in tim),flush=True)

def main():
    R.mkdir(exist_ok=True,mode=0o700)
    assert not END.exists(),'this original inference bank is already sealed'
    same=ROOT/'artifacts/REG1/conditional-prefix-convergence-fit/serial.lock'
    with (R/'launch.lock').open('a') as lock,same.open('a') as lease:
        for fd in (lock,lease):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        field=fixed_plan()
        if P.exists():assert read(P)==field
        else:put(P,field)
        before=physical(); width=admission(before)
        print('E11 measured admission',json.dumps(before),'workers',width,flush=True)
        if not width:return 4
        todo=[s for s in b.SEEDS if not all(receipt(f'{a}-{s}') for a in x.ARM)]
        if not todo: print('all workers already retained; sealing unchanged shards',flush=True)
        wall=time.monotonic(); launched=[]
        while todo:
            shard=todo[:width];todo=todo[width:]
            tasks=[]
            try:
                for s in shard:
                    fp=(R/f'seed-{s}.log').open('a');fp.write(f'\nlaunch {time.time()} base samples {before["sustained_idle_pct"]}\n');fp.flush()
                    child=subprocess.Popen(['/usr/bin/nice','-n','19',sys.executable,str(NAME),'--seed',str(s)],
                         stdout=fp,stderr=subprocess.STDOUT);fp.close()
                    tasks.append((s,child))
                print('E11 actual parallel shard',[(s,p.pid) for s,p in tasks],flush=True)
                launched+=list(dict(seed=s,pid=p.pid,admission=before) for s,p in tasks)
                rcp=R/f'admitted-{time.time_ns()}.json'
                put(rcp,dict(actors=launched[-len(tasks):],plan=sha(P),next_seeds=todo))
                for s,p in tasks:
                    assert p.wait(timeout=480)==0,f'seed {s}: see its own log'
            finally:
                # Do not let an exited controller hold an independent duplicate lease.
                for s,p in tasks:
                    if p.poll() is None:p.wait(timeout=480)
            if todo:
                before=physical()
                width=admission(before)
                if width==0:return 4
        done={k:receipt(k) for k in keys()}
        assert all(done.values())
        put(END,dict(plan=sha(P),all_native_seed_actor_receipts=done,fixed_bank=B_SHA,ordered_launches=launched,
              total_controller_wall_seconds=time.monotonic()-wall,post=physical(3),not_a_common_cost_benchmark=True,
              no_fit=True,exact_counts_still_require_cold_grade=True))
        print('sealed all E11 length native inference',sha(END),flush=True)
    return 0
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--seed':model(int(sys.argv[2]))
    else:raise SystemExit(main())
