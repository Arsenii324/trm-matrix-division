"""Finite original CPU E11 width-only adapter, source recurrence executed unchanged."""
from pathlib import Path
import fcntl, hashlib, inspect, json, os, re, shutil, subprocess, sys,time
from unittest.mock import patch
import extended_64 as x
from extended_64 import b, np,torch,net,fit,read,sha,put,ROOT
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
D=b.OUT/'wider-H12-H24-H64'; P=D/'primary'; NAME=Path(__file__).resolve(); I=D/'input-only.json'
OLD=b.OUT/'extension64'; O=b.OUT/'bank.npz'
OLD_COLD='da4dae7f2d6d0b6ebda7ab4c3e6d4f7885321875b925bd1aafa0da22bcd0bcb2'
INPUT='1465918284e08ffc271ff06e588c59b512f963bde4b68b6d2efe6719edc0ceed'
S=b.SEEDS; N=x.ARM; TABLE={12:32,24:32,64:16}
MODS=(
("def track(m,name,x,s,alpha):","def shape_track(m,name,x,s,alpha,shard):"),
("torch.arange(len(x.pins)).split(64)","torch.arange(len(x.pins)).split(shard)"),
("torch.randn((len(tok),16,32),generator=gen)","torch.randn((len(tok),batch.inputs.pins.shape[-1],32),generator=gen)"),
("np.ceil(len(x.pins)/64)","np.ceil(len(x.pins)/shard)"))
def adapt():
    raw=inspect.getsource(x.track)
    for a,c in MODS:
        assert raw.count(a)==1,a
        raw=raw.replace(a,c)
    space=dict(x.__dict__);space['guard']=midguard
    exec(compile(raw,str(NAME)+':four-proven-dimension-substitutions','exec'),space)
    return space['shape_track'],hashlib.sha256(raw.encode()).hexdigest()

def graph(A,rhs,known):
    a=torch.from_numpy(A.copy()).float();v=torch.from_numpy(rhs.copy()).float();p=torch.from_numpy(known).long()
    assert a.ndim==3 and a.shape[:2]==v.shape and a.shape[2]==p.shape[1] and a.shape[0]==p.shape[0]
    assert (a.sum(-1)==3).all() and torch.isin(v,torch.tensor([0.,1.])).all() and torch.isin(p,torch.tensor([-1,0,1])).all()
    t=torch.cat((F.one_hot(p+1,3).float(),a.transpose(1,2),v[:,None,:].expand(-1,p.shape[1],-1)),dim=-1)
    return net.tasks.Inputs('xor','test',t,p)
def unpack(f):
    m=(f.shape[-1]-3)//2;assert m>=6 and f.shape[-1]==2*m+3
    return f[...,:3],(f[...,3:3+m]>.5).transpose(1,2),f[:,0,3+m:]
def bind(self,batch):
    n=batch.inputs.pins.shape[-1]
    if self._bound is not batch.inputs:
        self._bound=batch.inputs
        self.flat=batch.inputs.features.flatten(0,1)
    return (batch.ix[:,None]*n+torch.arange(n)[None]).long()

def health(min_idle):
    assert not any((d/'PAUSE').exists() for d in (P,D,b.OUT,ROOT/'artifacts/REG1'))
    a=subprocess.check_output(['/usr/bin/top','-l','3','-s','1','-n','0'],text=True,timeout=12)
    idle=[float(n) for n in re.findall(r'([\d.]+)% idle',a)][1:]
    m=int(re.search(r'System-wide memory free percentage:\s*(\d+)',subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True)).group(1))
    v=subprocess.check_output(['/usr/bin/pmset','-g','therm'],text=True)
    free=shutil.disk_usage(D).free
    assert len(idle)==2 and min(idle)>=min_idle and m>=43 and free>4*(1<<30)+96*(1<<20),(idle,m,free)
    assert 'CPU_Speed_Limit' not in v and 'No thermal warning level has been recorded' in v,v
    return dict(cpu_idle_pct=idle,memory_available_pct=m,workspace_free_bytes=free,thermal=v.strip())
def midguard():return health(28)
def alive_sources():
    assert sha(I)==INPUT and sha(OLD/'independent-cold-proof.json')==OLD_COLD and sha(O)==x.KORIG
    own=read(I)
    assert own['source_hash']==sha(HERE/'wider_chain_inputs.py') and own['prelock']==sha(HERE/'wider-H12-H24-H64-prelock.md')
    return own

def init_actor(k,s):
    z0,_=x.verify_fixed(k,s)
    m,alpha,_,meta=b.checkpoint(k,s)
    assert meta['weights']==z0['checkpoint'] and alpha=={'strm':0,'attention':64,'pairs':32}[k]
    if k!='strm':
        i=m.head.model.inner
        assert i.level.config.step_size==alpha and type(i.embed_tokens) is net.RawRows
        if k=='attention':assert i.level.energy.mode=='clamp' and i.level.energy.strength==4
        if k=='pairs':assert isinstance(i.level.energy.proj,torch.nn.Identity) and tuple(i.level.energy.table.weight.shape)==(18,64)
    else:assert bool(m.hard) and m.width==32
    return m,alpha,meta['weights']

def strict_port(track):
    path=P/'native-H6-exact-source-gate.json'
    if path.exists():
        r=read(path);assert r['code']==sha(NAME) and r['total_raw_identical']==2949120
        return sha(path)
    with np.load(O,allow_pickle=False) as t:A,B,K,ids,grp=(t[h] for h in ('A','b','known','ids','group'))
    assert np.array_equal(np.flatnonzero(grp==0),np.arange(512))
    inp=[graph(A[:512,:6],B[:512,v,:6],K[:512]) for v in (0,1)]
    for v in (0,1):
        a=x.graph_tensors(dict(A=A[:512],b=B[:512,v],known=K[:512]),'test')
        assert torch.equal(a.pins,inp[v].pins) and torch.equal(a.features,inp[v].features)
    r={}; total=0
    for s in S:
        for k in N:
            m,alpha,weights=init_actor(k,s)
            with np.load(OLD/f'{k}-{s}.npz',allow_pickle=False) as q:
                fixed=q['margin'][:512];assert np.array_equal(q['ids'][:512],ids[:512])
            ref=read(OLD/f'{k}-{s}.json');assert ref['weights']==weights
            same=[];obs=[]
            for j in (0,1):
                obs0,clock=track(m,k,inp[j],s,alpha,64)
                tol=float(np.abs(obs0-fixed[:,j]).max());assert tol==0 and obs0.shape==fixed[:,j].shape, (k,s,j,tol)
                if k!='strm':assert clock['native_starts']==ref['time'][j]['native_starts'][:8]
                assert clock['actual_module_calls']==512
                same.append(obs0.size);obs.append(clock)
            r[f'{k}-{s}']=dict(
                identical_raw_values=sum(same),weights=weights,frozen_reference_sha=sha(OLD/f'{k}-{s}.npz'),
                original_R64_whole_trace_replayed=True,strict_no_reused_observed=True)
            total+=sum(same)
            print('E11-W exact H6 stored margins',k,s,sum(same),'CPU',round(sum(t['cpu'] for t in obs),3),flush=True)
    assert total==2949120
    out=dict(code=sha(NAME),patch_template=adapt()[1],original_cold=OLD_COLD,source_input=sha(O),
           original_native_fp32_backend=True,wide_held_shapes_not_read_before_gate=True,strict_geometries=512,
           all_weights_loaded_strictly=True,total_raw_identical=total,results=r)
    put(path,out);return sha(path)

def evaluate(h,s,k,data,lock):
    tag=f'H{h}-{k}-{s}'
    raw=P/f'{tag}.npz'; rec=raw.with_suffix('.json')
    if rec.exists():
        r=read(rec);assert r['plan']==lock and r['raw']==sha(raw);return sha(rec)
    assert not raw.exists(),f'prior {tag} unsealed; preserve and reconcile before replay'
    m,alpha,w=init_actor(k,s);obs=[];tape=[]
    A,B,K,ids=data
    assert A.shape==(64,h,2*h+1)
    for j in (0,1):
        d,t=trackfn(m,k,graph(A,B[:,j],K),s,alpha,TABLE[h])
        assert t['actual_module_calls']==64//TABLE[h]*64
        assert d.shape==(64,len(x.CAP),2*h+1) and np.isfinite(d).all()
        obs.append(d);tape.append(t)
    assert tape[0]['native_starts']==tape[1]['native_starts']
    rawhat=np.stack(obs,1)
    b.e.npz(raw,margin=rawhat,ids=ids)
    put(rec,dict(plan=lock,raw=sha(raw),weights=w,alpha=alpha,original_backend=sys.platform,
           no_fit=True,one_continued_nested_rollout=True,same_start_in_both_literal_views=True,
           per_view=tape,original_native_energy_normalization=True,energy_scalar_position_geometry_unused=True))
    print('E11-W wide real',h,k,s,'CPU(s)',round(sum(t['cpu'] for t in tape),4),
                 'actual calls',sum(t['actual_module_calls'] for t in tape),flush=True)
    return sha(rec)

def main():
    global trackfn
    assert sys.platform=='darwin'
    torch.set_num_threads(1);P.mkdir(exist_ok=True,mode=0o700)
    assert not (P/'complete.json').exists()
    isolated=ROOT/'artifacts/REG1/conditional-prefix-convergence-fit/serial.lock'
    with isolated.open('a') as other,(P/'single-CPU.lock').open('a') as lease:
      for fd in (lease,other):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
      own=alive_sources(); host=health(41)
      trackfn,source=adapt()
      with patch.object(net,'unpack',unpack),patch.object(net.RawRows,'bind',bind):
        q=strict_port(trackfn); assert q==sha(P/'native-H6-exact-source-gate.json')
        r=read(P/'native-H6-exact-source-gate.json')
        if not (P/'plan.json').exists():
            put(P/'plan.json',dict(input_only=INPUT,code=sha(NAME),adapted_source=source,qualified_H6=q,
               shapes=list(TABLE),step_caps=list(x.CAP),mini_batch={str(h):n for h,n in TABLE.items()},seeds=list(S),actors=list(N),
               one_mac_CPU=True,original_EBR_alpha={'attention':64,'pairs':32},no_hidden_adaptation=True))
        plan=P/'plan.json'; lock=sha(plan)
        assert read(plan)['qualified_H6']==q and read(plan)['code']==sha(NAME)
        print('E11-W stage native wider physically admitted',os.getpid(),host,flush=True)
        if not (P/'initial-admission.json').exists():put(P/'initial-admission.json',dict(pid=os.getpid(),phys=host,plan=lock))
        done={}
        for h in TABLE:
            health(35)
            p=D/f'H{h}-inputs.npz';assert sha(p)==own['primary_inputs'][str(h)]['data_sha']
            # No labels, ordering, roots, expected answer, or NPZ truth arrays are loaded here.
            with np.load(p,allow_pickle=False) as d:idata=tuple(d[n] for n in ('A','b','known','ids'))
            for s in S:
                for k in N:
                    tr=evaluate(h,s,k,idata,lock);done[f'H{h}-{k}-{s}']=tr
            for s in S:
                ref=[read(P/f'H{h}-{k}-{s}.json')['per_view'][0]['native_starts'] for k in ('attention','pairs')]
                assert len(ref[0])==64//TABLE[h] and ref[0]==ref[1]
        host_final=health(28)
        put(P/'complete.json',dict(plan=lock,numerical_only_raw_per_seed=done,original_H6=q,
          exact_same_ebr_cross_actors_seed_tape=True,native_physical_host_after=host_final,
          wider_weight_fit_count=0,grade_still_independent=True))
        print('E11-W all raw widths sealed',sha(P/'complete.json'),flush=True)
if __name__=='__main__':main()
