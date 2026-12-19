"""One unchanged width-shaped E11 recurrence, now recording every actual step."""
from pathlib import Path
import fcntl,os,sys
import wider_chain_replay as w
from wider_chain_replay import D,NAME,I,OLD,O,ROOT,INPUT,x,b,net,np,torch,read,sha,put,patch
P=D/'every-update'
E=tuple(range(1,65))
OLD_CAP=tuple(w.x.CAP)
C=Path(__file__).with_name('wider-H12-H24-H64-every-update.md')
Q=D/'primary/native-H6-exact-source-gate.json'
FLOOR={'atol':1e-4,'rtol':1e-5}
def qualify(track):
    dst=P/'all-physical-step-capture-source-gate.json'
    if dst.exists():
        r=read(dst);assert r['new_code']==sha(Path(__file__)) and r['old_exact_qualified']==sha(Q) and r['retained_identical_subset']==368640
        return sha(dst)
    with np.load(O,allow_pickle=False) as t:
        A,B,K,ids,grp=(t[h][:64] for h in ('A','b','known','ids','group'))
    assert (grp==0).all()
    inp=[w.graph(A[:,:6],B[:,v,:6],K) for v in (0,1)]
    total=0;r={}
    ix=[i-1 for i in OLD_CAP]
    for s in w.S:
      for k in w.N:
        m,alpha,weight=w.init_actor(k,s)
        with np.load(OLD/f'{k}-{s}.npz',allow_pickle=False) as f:
          old=f['margin'][:64];assert np.array_equal(f['ids'][:64],ids) and old.shape==(64,2,len(OLD_CAP),16)
        n=0
        for j in (0,1):
          new,t=track(m,k,inp[j],s,alpha,64)
          assert new.shape==(64,64,16) and t['actual_module_calls']==64
          assert np.array_equal(new[:,ix],old[:,j]),(k,s,j)
          n+=old[:,j].size
        r[f'{k}-{s}']=dict(unchanged_w=weight,old_subset_identical=int(n))
        total+=int(n)
    assert total==368640
    put(dst,dict(new_code=sha(Path(__file__)),old_exact_qualified=sha(Q),retained_identical_subset=total,
          all_step_capture_no_prior_branch_change=True,results=r))
    return sha(dst)

def main():
    assert sys.platform=='darwin'
    torch.set_num_threads(1)
    P.mkdir(mode=0o700,exist_ok=True)
    assert not (P/'complete.json').exists()
    assert read(Q)['total_raw_identical']==2949120 and read(Q)['code']==sha(NAME)
    assert not any((D/'primary').glob('H*-*.npz')) and (D/'primary/PAUSE').exists()
    p=ROOT/'artifacts/REG1/conditional-prefix-convergence-fit/serial.lock'
    with p.open('a') as other,(P/'single-CPU.lock').open('a') as lease:
      for fd in (other,lease):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
      w.P=P
      own=w.alive_sources(); host=w.health(36)
      w.x.CAP=E
      fn,signature=w.adapt();w.trackfn=fn
      with patch.object(net,'unpack',w.unpack),patch.object(net.RawRows,'bind',w.bind):
        q=qualify(fn)
        assert not any((D/'primary').glob('H*-*.npz'))
        plan=P/'plan.json'
        spec=dict(input_only=INPUT,adapter=sha(NAME),writer=sha(Path(__file__)),adapted_source=signature,after_new_all_step_capture_gate=q,
             locked_distance_response_definition=sha(C),score_margin_threshold=FLOOR,real_captured_updates=list(E),
             original_full_H6_extension=sha(OLD/'independent-cold-proof.json'),primary_R64=True,
             equal_shape_comparisons_only=False,each_step_extra=False,actual_shapes=list(w.TABLE),
             source_alpha={'attention':64,'pairs':32},one_mac_CPU=True,seeds=list(w.S),actors=list(w.N),batch_by_h={str(h):v for h,v in w.TABLE.items()})
        if plan.exists():assert read(plan)==spec
        else:put(plan,spec)
        lock=sha(plan)
        if not (P/'initial-admission.json').exists():put(P/'initial-admission.json',dict(pid=os.getpid(),phys=host,plan=lock))
        print('E11-W latest owner: positive H6 decoder capture, actual full per-step native PID',os.getpid(),q,host,flush=True)
        done={}
        for h in w.TABLE:
            fig=w.health(34)
            p0=D/f'H{h}-inputs.npz';assert sha(p0)==own['primary_inputs'][str(h)]['data_sha']
            with np.load(p0,allow_pickle=False) as d:idata=tuple(d[n] for n in ('A','b','known','ids'))
            for s in w.S:
                for k in w.N:
                    # No duplicate fit; exact immutable inference proof first.
                    tag=f'H{h}-{k}-{s}'; done[tag]=w.evaluate(h,s,k,idata,lock)
                for j in (0,1):
                    ref=[read(P/f'H{h}-{k}-{s}.json')['per_view'][j]['native_starts'] for k in ('attention','pairs')]
                    assert len(ref[0])==64//w.TABLE[h] and ref[0]==ref[1]
            put(P/f'H{h}-raw-complete.json',dict(shape=h,plan=lock,exact_actors={k:v for k,v in done.items() if k.startswith(f'H{h}-')},
                 phys_before=fig,same_EBR_starts=True,native_only=True))
        after=w.health(26)
        put(P/'complete.json',dict(lock=lock,actual_physical_all_seeds=done,native_after=after,same_EBR_starts=True,
          full_R64_trajectory_not_restarts=True,no_fit=True,require_independent_grade=True))
        print('E11-W owner every-update physical all outputs sealed',sha(P/'complete.json'),flush=True)
if __name__=='__main__':main()
