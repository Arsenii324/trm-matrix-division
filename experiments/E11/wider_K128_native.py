"""One continuous native width-shaped E11 rollout to 128; archived K1..64 must be exact."""
from pathlib import Path
import fcntl,hashlib,inspect,math,os,sys,subprocess,time
import wider_chain_replay as w
from wider_chain_replay import D,ROOT,x,b,fit,net,np,torch,read,sha,put,patch
HERE=Path(__file__).resolve().parent
P=D/'exact-128'; PRI=D/'every-update'; PRE=HERE/'wider-K128-prelock.md'
OLD='85319bc180b7f6216eaed2ba8786e94d55beecd37e17439b1f7cb467a8da1581'
COLD='7fb9b1d6e5fbd921d42abb45a730e2ab5eaa18083ce93fe29576851410956102'
CAP=tuple(range(1,129)); horizon=128
DIMS=(
 ("def shape_track(m,name,x,s,alpha,shard):","def shape_track(m,name,x,s,alpha,shard,horizon):"),
 ("bcpu=np.zeros(64,float)","bcpu=np.zeros(horizon,float)"),
 ("m(batch,64)[0]","m(batch,horizon)[0]"),
 ("cycles=64,noise_scale","cycles=horizon,noise_scale"),
 ("[torch.zeros_like(z0)]*64)[1]","[torch.zeros_like(z0)]*horizon)[1]"),
 ("assert len(trace)==64 and not ticks","assert len(trace)==horizon and not ticks"),
 ("int(np.ceil(len(x.pins)/shard))*64","int(np.ceil(len(x.pins)/shard))*horizon"))
def live_health(r):w.P=P;return w.health(r)
def guard():return live_health(24)
def adapter():
    raw=inspect.getsource(x.track)
    for a,c in (*w.MODS,*DIMS):
        assert raw.count(a)==1,a
        raw=raw.replace(a,c)
    space=dict(x.__dict__);space['guard']=guard;space['CAP']=CAP
    exec(compile(raw,f'{__file__}:narrow-clock-replacement','exec'),space)
    return space['shape_track'],hashlib.sha256(raw.encode()).hexdigest()

def origin():
    s=w.alive_sources()
    assert sha(PRI/'complete.json')==OLD and sha(PRI/'independent-propagation-cold.json')==COLD
    base=read(PRI/'complete.json')
    assert base['same_EBR_starts'] and base['full_R64_trajectory_not_restarts'] and base['lock']==sha(PRI/'plan.json')
    v=read(PRI/'plan.json')
    assert v['real_captured_updates']==list(range(1,65)) and v['batch_by_h']=={str(k):i for k,i in w.TABLE.items()}
    return s,base

def rec(tag):
    p=P/f'{tag}.npz';j=p.with_suffix('.json')
    if not j.exists():assert not p.exists(),f'{tag}: unsealed raw data must be reconciled, not overwritten';return None
    r=read(j);assert sha(p)==r['raw'] and sha(P/'plan.json')==r['plan']
    assert r['K1_to_K64_equal_all_raw_float_values'] and r['real_iterations']==128
    return sha(j)

def shard(s):
    torch.set_num_threads(1)
    assert s in w.S
    with (P/f'seed-{s}.lock').open('a') as lock:
      fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
      own,base=origin();track,signature=adapter()
      pla=sha(P/'plan.json')
      assert read(P/'plan.json')['loop_source']==signature
      with patch.object(net,'unpack',w.unpack),patch.object(net.RawRows,'bind',w.bind):
        for h,B in w.TABLE.items():
          assert not (P/'PAUSE').exists()
          file=D/f'H{h}-inputs.npz';assert sha(file)==own['primary_inputs'][str(h)]['data_sha']
          with np.load(file,allow_pickle=False) as d:A,bv,K,ids=(d[n] for n in ('A','b','known','ids'))
          for k in w.N:
            tag=f'H{h}-{k}-{s}'
            if rec(tag):continue
            R=PRI/f'{tag}.npz';m0=R.with_suffix('.json');old=read(m0)
            assert sha(m0)==base['actual_physical_all_seeds'][tag] and sha(R)==old['raw']
            m,alpha,wh=w.init_actor(k,s);assert wh==old['weights'] and alpha==old['alpha']
            with np.load(R,allow_pickle=False) as q:
                prev=q['margin']; assert np.array_equal(q['ids'],ids)
            assert prev.shape==(64,2,64,2*h+1)
            view=[];tim=[]
            for j in (0,1):
                y,r=track(m,k,w.graph(A,bv[:,j],K),s,alpha,B,horizon)
                assert y.shape==(64,128,2*h+1)
                if not np.array_equal(y[:,:64],prev[:,j]):
                    print('Original K1..64 raw mismatch; unadmitted',h,k,s,j,float(np.abs(y[:,:64]-prev[:,j]).max()),flush=True)
                    raise RuntimeError('No widening of numeric tolerance or claim permitted')
                assert r['actual_module_calls']==64//B*128 and r['native_starts']==old['per_view'][j]['native_starts']
                view.append(y);tim.append(r)
            newz=np.stack(view,1)
            out=P/f'{tag}.npz';b.e.npz(out,margin=newz,ids=ids)
            put(out.with_suffix('.json'),dict(plan=pla,raw=sha(out),weights=wh,alpha=alpha,old_output_sha=sha(R),old_actor_record=sha(m0),
                 per_view=tim,old_raw_values_exact=int(prev.size),K1_to_K64_equal_all_raw_float_values=True,real_iterations=128,
                 continuous_not_restarted=True,one_CPU_thread=True,physical_host_backend='Mac arm64 CPU',actual_pid=os.getpid()))
            print('E11 K128 exact',h,k,s,'K1..64 values',prev.size,'CPU',round(sum(p['cpu'] for p in tim),4),flush=True)

def main():
    assert sys.platform=='darwin'
    P.mkdir(mode=0o700,exist_ok=True)
    assert not (P/'complete.json').exists()
    source,b=origin()
    fw=ROOT/'artifacts/REG1/conditional-prefix-convergence-fit/serial.lock'
    with (P/'launch.lock').open('a') as lk,fw.open('a') as lane:
      for f in (lk,lane):fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
      host=live_health(38)
      spare=min(host['cpu_idle_pct']); m=host['memory_available_pct']
      n=3 if spare>=72 and m>=54 else (2 if spare>=58 and m>=48 else 1)
      if host['workspace_free_bytes']<4*(1<<30)+240*(1<<20):return 4
      _,signature=adapter()
      P0=P/'plan.json'
      spec=dict(scope=sha(PRE),writer=sha(Path(__file__)),loop_source=signature,old_native_K64=OLD,old_cold=COLD,
        shape_input=sha(D/'input-only.json'),batches={str(h):i for h,i in w.TABLE.items()},ring_continuous=True,actual_NA_max=128,seeds=list(w.S),models=list(w.N),no_new_hyperparam=True)
      if P0.exists():assert read(P0)==spec
      else:put(P0,spec)
      todo=[s for s in w.S if not all(rec(f'H{h}-{k}-{s}') for h in w.TABLE for k in w.N)]
      processes=[]
      while todo:
         wave=todo[:n];todo=todo[n:];self=[]
         for s in wave:
            with (P/f'seed-{s}.log').open('a') as log:
                p=subprocess.Popen(['/usr/bin/nice','-n','19',sys.executable,'-u',__file__,'--shard',str(s)],
                               stdout=log,stderr=subprocess.STDOUT)
            self.append((s,p))
         q=dict(actual_native_seed_PIDs=[(s,p.pid) for s,p in self],source=sha(P0),preflight=host)
         put(P/f'admission-{time.time_ns()}.json',q)
         processes+=q['actual_native_seed_PIDs']
         print('E11 exact K128 actual one-thread shards',q,flush=True)
         failed=[s for s,p in self if p.wait()!=0]
         assert not failed,('native clocks stopped; inspect exact per-seed evidence',failed)
         if todo:host=live_health(38);n=1
      done={}
      for s in w.S:
       for h in w.TABLE:
        for k in w.N:
         tag=f'H{h}-{k}-{s}';done[tag]=rec(tag)
        for j in (0,1):
            t=[read(P/f'H{h}-{k}-{s}.json')['per_view'][j]['native_starts'] for k in ('attention','pairs')]
            assert len(t[0])==64//w.TABLE[h] and t[0]==t[1]
      assert all(done.values())
      old_cells=sum(read(P/f'{p}.json')['old_raw_values_exact'] for p in done)
      put(P/'complete.json',dict(plan=sha(P0),old_lock=OLD,actual_K128_shape_preserving_raw=done,
          old_K1_to_K64_exact_count=old_cells,native_seed_processes=processes,step_count=128,
          one_continuous_rollout=True,no_fit=True,require_independent_both_whole_ledger=True))
      print('E11-K128 all exact raw sealed',sha(P/'complete.json'),old_cells,flush=True)
    return 0
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--shard':shard(int(sys.argv[2]))
    else:raise SystemExit(main())
