#!/usr/bin/env python3
"""R64 clean n=16 fixed XOR: frozen source operators, real stateful updates, no verifier imported."""
from pathlib import Path
import numpy as np,sys,json,hashlib,time,os,subprocess,fcntl,stat
W=Path(sys.argv[1]).resolve();Q=Path(sys.argv[2]).resolve(); action=sys.argv[3]
D=W/'sapfir-colab-verification-20261218';H=D/'strm-author-clean16/exposure-H16'
U=D/'confidence-order-xor16';C=U/'conditioning'; X=W/'xor-sapfir05'
GA='835a671ae74e3f28333e327fffb8236c52288f9f516ab3fe37d0a331eb29a57a'
BASEK=(4,8,16,32,64)
SRC=[C/'fit4.py',U/'infer_u.py',U/'next/component.py',U/'common.py',X/'xor_models.py',X/'vendor/ebr/models/energy.py',X/'vendor/ebr/models/losses.py',X/'vendor/ebr/models/attention.py',C/'evaluate4.py',W/'ebr-xor-native-training/fit_native.py',W/'ebr-xor-input-information/features.py']
FAM=('strm','ebr'); MOD=('RAW','FULL'); SEED=tuple(map(int, __import__("os").environ["SAPFIR_FIT_IDS"].split(",")))
hh=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
jj=lambda p:json.loads(Path(p).read_bytes())
def dump(p,z):
    t=p.with_suffix(p.suffix+'.next');assert not p.exists()and not t.exists()
    with t.open('x')as f:json.dump(z,f,sort_keys=True,allow_nan=False,indent=2);f.write('\n')
    t.rename(p)
def ssave(p,**d):
    t=p.with_suffix('.next.npz');assert not p.exists()and not t.exists()
    with t.open('xb') as f:np.savez_compressed(f,**d)
    t.rename(p)
def gate(need=1.15):
    assert os.getpriority(os.PRIO_PROCESS,0)>=19 and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE'))
    assert Path('/dev/shm').stat().st_dev!=W.stat().st_dev and Q.stat().st_dev==Path('/dev/shm').stat().st_dev and stat.S_IMODE(Q.stat().st_mode)==0o700
    assert hh(H/'admission.py')==GA
    z=subprocess.run([sys.executable,'-B',str(H/'admission.py'),str(D)],capture_output=True,check=True)
    g=json.loads(z.stdout);assert g['ok'] and min(g['idle_cores'])>=need and max(g['steal'])<.19 and g['mem']>2*(1<<30)
    assert sum(p.stat().st_blocks*512 for p in Q.rglob('*')if p.is_file())<12<<20
    return g
def arc(f,m,sd):
    tag=f'{f}-{m}-s{sd}-show-uni';a=C/'fits'/tag/'w960.pt';b=C/'out'/(tag+'-w960.npz');c=C/'fits'/tag/'complete.json';r=jj(b.with_suffix('.json'))
    assert r['weights']==hh(a)==jj(c)['weights']['960'] and r['input']==hh(C/'protected-input.npz')and r['raw']==hh(b) and r['eval']==hh(C/'evaluate4.py')
    return tag,a,b,r
def freeze():
    one=gate(); z=C/'protected-input.npz'; assert jj(C/'data-lock.json')['input']==hh(z)
    p={}
    for f in FAM:
      for m in MOD:
       for sd in SEED:
        root,a,b,r=arc(f,m,sd);p[root]={'weights':hh(a),'weight_rel':str(a.relative_to(W)),'first_expected':hh(b),'baseline_rel':str(b.relative_to(W))}
    dump(Q/'LOCK-NATIVE.json',dict(plan=hh(Q/'PLAN.md'),eval=hh(__file__),sources={str(p.relative_to(W)):hh(p)for p in SRC},input=str(z.relative_to(W)),input_sha=hh(z),depth=list(BASEK),physical_start_count={'strm':1,'ebr_primary':1,'ebr_alt':4},models=p,case_selection='all 576 actual rows; no restriction chosen on outcomes',first_gate=one,recorded=time.time()))
    print('R64-X FROZEN',hh(Q/'LOCK-NATIVE.json'),'source slots',len(p),'cores',one['idle_cores'],flush=True)
def go(f):
    assert f in FAM
    dl=jj(Q/'LOCK-NATIVE.json');assert dl['plan']==hh(Q/'PLAN.md') and dl['eval']==hh(__file__)and all(hh(W/k)==v for k,v in dl['sources'].items())
    assert hh(W/dl['input'])==dl['input_sha'];g=gate()
    q=(Q/f'{f}.lease').open('a');fcntl.flock(q,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(C));from fit4 import cmp,cm,xm,T,h
    import infer_u as iu
    assert str(T.__version__).startswith('2.8.0')and T.get_num_threads()==T.get_num_interop_threads()==1
    assert int(next(x.split()[1]for x in Path('/proc/self/status').read_text().splitlines()if x.startswith('Threads:')))==1
    from models.losses import log_stablemax
    pp=lambda l:log_stablemax(l.detach().double(),-1).exp()[...,1].numpy().astype('f4')
    d=cm.getinput(W/dl['input'])
    assert len(d['ids'])==576 and 'targets'not in d and 'y'not in d and d['known'].shape==(576,16)and d['A'].shape==(576,20,16)
    for m in MOD:
      assert m in ('RAW','FULL')
      for sd in SEED:
       before=gate();tag,a,b,_=arc(f,m,sd); s=dl['models'][tag]
       assert s['weights']==hh(a)and s['first_expected']==hh(b)
       o=Q/('return-'+tag+'.npz');j=o.with_suffix('.json')
       if j.exists():
        r=jj(j);assert hh(o)==r['raw'] and r['lock']==hh(Q/'LOCK-NATIVE.json')
        continue
       if o.exists():raise RuntimeError('Aborted atomic result; retain and inspect before restart')
       torch_seed=451113
       T.manual_seed(torch_seed);net,_=cmp.mod(f,sd,m);obj=T.load(a,map_location='cpu',weights_only=True);assert obj['step']==960 and obj['tag']==tag
       net.load_state_dict(obj['weights'],strict=True);net.eval();T.set_grad_enabled(False);xm.feats=cmp.stock(m)
       ref=dict(np.load(b,allow_pickle=False));assert np.array_equal(ref['ids'],d['ids'])
       n=len(d['ids']);ys=np.full((5,n,16),255,dtype='u1');p1=np.empty_like(ys,dtype='f4')
       mxmotion=np.empty((5,n),'f4')
       if f=='ebr':
        alt=np.full((4,n,16),255,dtype='u1');an=np.empty((4,n),'f4');ar=np.empty_like(an)
       counted=(net.head.model.inner.level if f=='ebr' else net.block);count=[0,0]
       def moved(mod,inp):count[0]+=1;count[1]+=len(inp[0] if f=='ebr' else inp[1])
       handle=counted.register_forward_pre_hook(moved)
       qual=0;qual_micro=0;time0=time.process_time();wall0=time.perf_counter();cpu_read=0.;lens=0;init=0;live_rng={}
       for cell in range(12):
        ii=np.flatnonzero(d['cell']==cell);assert len(ii)==48
        for off in range(0,len(ii),32):
         ix=ii[off:off+32];k=d['known'][ix];x=xm.from_np(dict(A=d['A'][ix],b=d['b'][ix],known=k),np.arange(len(ix)),'cpu')
         if f=='ebr':
          nm=net.head.model.inner;ids=nm.embed_tokens.bind(x); ba={'inputs':ids};emb=nm.input_embeddings(ids);cos=nm.cos_sin()
         else:
          esc=net.rows.full(x);r=net.rates[None,None,:];cs=net.rope()
         nlan=(4 if f=='ebr' else 1);K=(64,16,16,16)
         for s0 in range(nlan):
          nstep=K[s0];ixc=0;init+=len(ix);last=None
          if f=='ebr':
           z,eps,rs=iu.tapes(net,ix,k,sd,s0,0,nstep);live_rng[f'{ix[0]}/{s0}']=int(rs);orig=z.detach().clone()
          else:z=net.start.expand_as(esc);orig=z.detach().clone()
          for t in range(1,nstep+1):
           old=z
           if f=='ebr':z=nm.level(z,emb,cos,noise=eps[t-1])
           else:
            block=net.block(cs,net.a.rms_norm(z,1e-5)+esc)
            z=z+r*(block-z)
           if t not in BASEK:continue
           r0=time.process_time()
           if s0==0:
            feat=(nm.decode(z).contiguous()if f=='ebr' else net.read(net.a.rms_norm(z[...,xm.WIDTH//2:],1e-5)))
            ys[ixc,ix]=feat.argmax(-1).cpu().numpy();p1[ixc,ix]=pp(feat);mxmotion[ixc,ix]=(z-old).flatten(1).norm(dim=1).detach().numpy()
            if t==4 and cell==0:
             # Direct entire segment (not an auxiliary warm-start). Exactly original fit, data order and random tape.
             aft=count[1]
             if f=='ebr':
              zz,ll,_,_=nm.rollout(orig,ba,net.a.SegmentPlan(cycles=4),noise=eps[:4]);assert T.equal(z,zz)
             else:ll=net.run(x,4)[0]
             qual_micro+=count[1]-aft;assert T.equal(feat,ll);qual+=len(ix)
            if t==64 and cell==0 and off==0:
             aft=count[1]
             if f=='ebr':
              zz,ll,_,_=nm.rollout(orig,ba,net.a.SegmentPlan(cycles=64),noise=eps);assert T.equal(z,zz)
             else:ll=net.run(x,64)[0]
             qual_micro+=count[1]-aft;assert T.equal(feat,ll)
            ixc+=1
           if f=='ebr' and t==16:
            alt[s0,ix]=nm.decode(z).argmax(-1).detach().numpy()
            an[s0,ix]=nm.level.energy(nm.level.normalize_descent_state(z),emb,cos).detach().numpy()
            ar[s0,ix]=nm.level.energy(z,emb,cos).detach().numpy()
           cpu_read+=time.process_time()-r0
       handle.remove()
       actual=count[1]-qual_micro;assert actual==(112 if f=='ebr' else 64)*n
       assert init==n*(4 if f=='ebr' else 1) and qual==48 and qual_micro==48*4+32*64 and np.isfinite(mxmotion).all()
       k=d['known'];ff=np.where(k>=0,k,ys[0]);assert np.isin(ys,(0,1)).all()and np.array_equal(ref['parallel'],ff)and np.array_equal(ref['parallel_p1'],p1[0]),(f,m,sd,float(abs(ref['parallel_p1']-p1[0]).max()))
       dt=time.process_time()-time0; wt=time.perf_counter()-wall0
       out=dict(ids=d['ids'],depth=np.array(BASEK),raw=ys,prob1=p1,relative_moves_unnormalized=mxmotion)
       if f=='ebr':
        assert np.isin(alt,(0,1)).all() and np.array_equal(ys[2],alt[0]) and np.isfinite(an).all()and np.isfinite(ar).all()
        out|=dict(alt16=alt,alt16_E_RMS=an,alt16_E_raw=ar)
       ssave(o,**out)
       after=gate();r=dict(lock=hh(Q/'LOCK-NATIVE.json'),raw=hh(o),model=tag,weight=s['weights'],primary_actual_calls_one_chain=64,
          alternate_source_calls_per_chain=16 if f=='ebr'else None,alternate_independent_starts=4 if f=='ebr'else None,first_audit_4=qual,
          first_4_exact_all_ids_prob_words=True,direct_whole_64_equal_for=32,call_shape_sum=count[1],qualified_calls=count[1]-actual,actual=actual,
          primary_compute_per_board=64,actual_tasks=n,n_independent_fit_start_seeds=1,live_initializations=init,noise_tapes_seeds=live_rng,
          cpu_seconds=dt,wall_seconds=wt,cpu_readout_and_qualification_seconds=cpu_read,
          topology='without feedback (single full vector); given restore only from original public partial input',
          min_space_and_cpu_before=before,after=after,train_config=dict(steps=960,hidden=int(xm.WIDTH),base_native_cycles=4,base_grad=2))
       dump(j,r);print('REAL SEALED R64-X',tag,r['raw'],round(dt,2),count[1],flush=True)
if action=='freeze':freeze()
elif action=='go':go(sys.argv[4])
else:raise SystemExit(action)
