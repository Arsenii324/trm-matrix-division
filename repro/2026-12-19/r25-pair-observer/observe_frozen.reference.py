"""Historical R25 DEV observer; does not train/read held or alter returned decisions. This is a source reference; use verify.py for the released archive."""
import contextlib,hashlib,importlib,os,sys,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

W=Path(os.environ['R25_REFERENCE_WORKSPACE']).resolve()
C=W/'r20-random-factorial-seed29'
sys.path.insert(0,str(C/'experiments/R25-mixed-random-scratch'))
import fit_native as f
import grade_dev as g
from bench_bank import check,read,sha,put,savez

O=Path(__file__).resolve().parent
DATA=W/'r25-raw-random-chain-fixtures'
ST=f.OUT/'fits/pairs-n24-long-s29-lr1.0-anchored-g8'
G0=f.OUT/'dev/pairs-n24-long-s29-lr1.0-anchored-g8--stage-320--N48--alpha48'
CAPS=(8,16,24,28,32,36,48,64,96,128)
TK=(32,64,128); N=32; M=36; S=29; ALPHA=48
FROZEN={DATA/'registration.json':'b2aa19349b46996340231c03cc55a1c83c119ca52b753e69d758bda66f515c12',
        DATA/'dev-n24-m36.npz':'471ee4c3861de24c77e26cd6d77ba7e6f809a1ee6b0c133ec833134ffa956c60',
        ST/'stage-640.json':'5e07ccf383fe6f66669ab2fd230f4553a6b177d8d0c947d911db67e5b04a44f8',
        ST/'640.pt':'979d5de367b49826efa5ef3493c64c21a0fb0800aa41f5f84f62ac4895ecd7dd',
        ST/'stage-320.json':'f64e844df1602043002eebcac614bc12e48ea5cbab85675b8e1a3c9249e5e9a3',
        ST/'320.pt':'0a433f47ec8f129a880709ed8860320c3ecddca5492cb9a2188dd3de1ac87e99',
        G0.with_name(G0.name+'.json'):'020a6bbba6399b02b4ce85d88bd889cd1f21a3ffb218823c257d9d6f1221a91a',
        G0.with_name(G0.name+'.npz'):'e4eae405df4fedbf0a9a20311f93e4d11db3e608e197303e0e319a59f0b11fe2',
        Path(g.__file__):'35b0105410d53ddc27b86c3e44bf57da3e57de6de9b0bbb644212950548ed2ae',
        C/'experiments/L19/l19_infer.py':'3eab70025030e0bdc65faf066d931a568ea51d0a8d1478c738a61608edfac8c6'}
dsh=lambda x:hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
original_opening=g.infer.__globals__['opening']

def start(r,j,shape,W0):
    if r==0:return original_opening(S,M,j,shape,W0)
    z=int(np.random.SeedSequence([20261219,71113,S,M,r,j]).generate_state(1,dtype=np.uint64)[0])
    return torch.randn((shape,W0,32),generator=torch.Generator().manual_seed(z))

def infer(m,A,b,P,caps=CAPS):
    return g.infer(m,'pairs',dict(A=A,b=b[:,None],known=P),S,M,caps,
      batch=8,mult=ALPHA/f.t.alpha('pairs','reach'))

def capture(m,A,b,P,rep):
    i=f.t.inner(m);ii=i.level;em=importlib.import_module(type(ii).__module__)
    check(ii.config is i.config and not ii.config.descent_wrapper_compile and not ii.config.energy_compile,
          'this observer is restricted to the existing eager device actor')
    check(ii.config.convergence_window==2,'source window no longer two moves')
    check(i.lm_head.bias is None,'projection readout control assumes zero bias')
    II=[]; block_d=[]; pvsign=[]; actual_starts={}
    i.eval();i.config.step_size=ALPHA
    for j in range(len(A)//8):
        sl=slice(8*j,8*j+8); pp=P[sl]; free=torch.tensor(pp<0)
        x=f.t.tensors(A[sl],b[sl],pp,'eval');lot=x.batch(torch.arange(8))
        tok=i.embed_tokens.bind(lot)
        zs=start(rep,j,8,f.N)
        actual_starts[j]=dsh(zs.numpy())
        plan=f.t.net.vendor.SegmentPlan(cycles=128,noise_scale=zs.new_tensor(0.))
        c=0;states={0:zs};proj={};pre={};used=[];want={k-v for k in CAPS for v in (0,1,2)}
        op=em._step_and_project
        def see_step(v,grad,a,z,active,eps):
            out=op(v,grad,a,z,active,eps)
            if c+1 in CAPS:
                with torch.no_grad():
                    check(active is None and int(a)==ALPHA,'scoped math changed')
                    pre1=v.detach()-a*grad.detach()
                    ppred=em.sphere(pre1,eps)
                    check(torch.equal(out,ppred),'observed summary is not the native projection')
                    proj[c+1]=pre1.square().mean((1,2)).sqrt().clamp_min(eps)
                    if c+1 in TK:pre[c+1]=pre1
            return out
        def see(mod,args,z):
            nonlocal c
            c+=1
            if not used:used.extend(args[1:3])
            if c in want:states[c]=z.detach()
        tic=time.process_time();wall=time.perf_counter()
        with torch.no_grad(),patch.object(em,'_step_and_project',see_step),ii.register_forward_hook(see):
            _,logits,q0,_=i.rollout(zs,{'inputs':tok},plan,noise=[torch.zeros_like(zs)]*128)
        elapsed=[time.process_time()-tic,time.perf_counter()-wall]
        check(c==128 and tuple(proj)==CAPS and len(used)==2,'not one physical 128-step path')
        bitems=[]
        with torch.no_grad():
            for k in CAPS:
                z=states[k]; p1=states[k-1];p2=states[k-2]
                zlog=i.decode(z)
                if k==128:check(torch.equal(zlog,logits),'capture changed native readout')
                marge=zlog[...,1]-zlog[...,0]
                y=np.where(pp>=0,pp,zlog.argmax(-1).numpy()).astype(np.uint8)
                en=ii.energy(ii.normalize_descent_state(z),*used)
                er=ii.energy(z,*used)
                q=i.convergence_logit([(p2,p1),(p1,z)])
                if k==128:check(torch.equal(q,q0),'wrong convergence motion window')
                def token_moves(a,b):
                    return (a-b).square().mean(-1).sqrt()
                d0=(token_moves(z,p1)+token_moves(p1,p2))*.5
                d1=(token_moves(ii.normalize_descent_state(z),ii.normalize_descent_state(p1))+
                    token_moves(ii.normalize_descent_state(p1),ii.normalize_descent_state(p2)))*.5
                get_mean=lambda y:(y*free).sum(1)/free.sum(1)
                conf=marge.abs().masked_fill(~free,torch.inf).amin(1)
                row=dict(bits=y,energy=en.numpy(),energy_raw=er.numpy(),convergence_q=q.numpy(),
                         free_raw_move=get_mean(d0).numpy(),free_normalized_move=get_mean(d1).numpy(),
                         raw_min_conf=conf.numpy(),pre_board_rms=proj[k].numpy(),
                         post_board_rms=z.square().mean((1,2)).sqrt().numpy())
                if k in TK:
                    pl=i.decode(pre[k]); pm=pl[...,1]-pl[...,0]
                    check(torch.allclose(marge*proj[k][:,None],pm,rtol=1e-4,atol=2e-6),'readout projection scale identity failed')
                    s=(marge.sign()!=pm.sign())&free
                    stable=s&(marge.abs()>2e-6)&((pm/proj[k][:,None]).abs()>2e-6)
                    check(not stable.any(),'unexpected stable sign introduced by board scalar')
                    pvsign.append([int(k),int(s.sum()),int(stable.sum())])
                    row.update(margin=marge.numpy(),margin_pre_projection=pm.numpy(),
                               move_raw_token=d0.numpy(),move_norm_token=d1.numpy())
                bitems.append(row)
        check(all(np.isfinite(val).all() for q in bitems for val in q.values()),'nonfinite archived observer field')
        d={k:np.stack([q[k]for q in bitems if k in q],1) for k in bitems[-1]}
        II.append(d);block_d.append(elapsed)
    ret={key:np.concatenate([z[key]for z in II],0)for key in II[-1]}
    return ret,actual_starts,np.sum(block_d,0).tolist(),pvsign

def run():
    check(sys.platform=='linux' and not torch.cuda.is_initialized() and O.parent==Path('/dev/shm')
          and (O.stat().st_mode&0o777)==0o700,'use only admitted private owner Cloud RAM CPU')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    check(not any((O/x).exists() for x in ('capture.json','traces.npz')),'existing result protected')
    for p,s in FROZEN.items():check(sha(p)==s,f'source identity changed: {p.name}')
    x,_=g.contents(DATA,24,M,N); A,b,P=(x['A'],x['b'],x['known'][:,1])
    check(P.shape==(N,81) and ((P<0).sum(1)==16).all(),'only fixed 8 observed/16 free')
    t0=time.monotonic()
    with patch.object(f.t.net,'unpack',f.t.unpack),patch.object(f.t.net.RawRows,'bind',f.t.bind):
        m0,mf0,w0,dose0=g.load(ST/'stage-320.json')
        r0,cl0=infer(m0,A[:8],b[:8],P[:8])
        with np.load(G0.with_name(G0.name+'.npz'),allow_pickle=False) as z:
            p0=tuple(z['caps']); orig=z['m36-one-third-boards'][:8]
            check(np.array_equal(z['m36-one-third-ids'][:8],x['ids'][:8]),'bad old row/order')
            common=tuple(k for k in CAPS if k in p0)
            check(len(common)>=7 and np.array_equal(r0[:,0,[CAPS.index(k)for k in common]],orig[:,[p0.index(k)for k in common]]),
                  'exact old actual DEV control mismatch')
        check(cl0['start_sha'][0]==read(G0.with_name(G0.name+'.json'))['cells']['m36-one-third']['clock']['start_sha']['0'],'known start0 mismatch')
        m,mf,w,dose=g.load(ST/'stage-640.json');check(dose==640 and mf['host']['platform']=='linux' and mf['seed']==S,'not pinned same device')
        base,control=infer(m,A,b,P)
        D=[];starts=[]; clocks=[]; sign=[]
        for r in range(4):
            one,rr,clock,s=capture(m,A,b,P,r)
            if r==0:
                check(rr==control['start_sha'] and np.array_equal(one['bits'],base[:,0]),'same start original actor and capture disagree')
            D.append(one);starts.append(rr);clocks.append(clock);sign.extend(s)
    check(len({q for d in starts for q in d.values()})==4*(N//8),'candidate draws are not distinct')
    px=O/'traces.npz'
    savez(px,ids=x['ids'],K=np.asarray(CAPS),tensor_K=np.asarray(TK),primary_bits=base[:,0],**{k:np.stack([a[k]for a in D],1) for k in D[0]})
    check(px.stat().st_size<2*1024**2,'output exceeds admitted RAM-only bound')
    put(O/'capture.json',dict(scope='fixed exposed random DEV only; native CPU frozen checkpoint; checker not used by actors',
        stage=dose,weight_sha=w,verified_stage320_matched_archived_caps=common,stage320_rows=8,model_host=mf['host'],
        file_sha=sha(px),prelock_sha=sha(O/'PRELOCK.md'),source_sha=sha(Path(__file__)),frozen={str(k.relative_to(W)):v for k,v in FROZEN.items()},
        geometry_ids_sha=dsh(x['ids']),starts=starts,active_free=16,total_known_active=8,shape=[32,36,81],B=8,
        primary_exact_vs_native_words=int(base[:,0].size),selector_pool_used_by_primary=False,
        true_pool_steps_per_start=128,total_pool_calls=4*(N//8)*128,base_control_module_calls=control['physical_module_calls'],
        known_old_control_module_calls=cl0['physical_module_calls'],pool_rollout_cpu_and_wall_per_start=clocks,
        raw_projection_sign_check_count_by_block=sign,held_opened=False,no_training=True,wall_seconds=time.monotonic()-t0))
    print('frozen CPU DEV observer complete',sha(O/'capture.json'),sha(px),px.stat().st_size,flush=True)
if __name__=='__main__':run()
