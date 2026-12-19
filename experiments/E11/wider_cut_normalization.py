"""One physical pass to test whether a disconnected EBR effect is only global scale."""
from pathlib import Path
import fcntl,sys,time,hashlib,json
import wider_chain_replay as w
from wider_chain_replay import D,ROOT,b,x,fit,net,np,torch,read,sha,put,patch
P=D/'matched-cut-next'; SOURCE='efa5938068ef396d2a928dc7be85cef2bdd23953fc3359f4e1fdf7c8721768f6'
GATE='7fb9b1d6e5fbd921d42abb45a730e2ab5eaa18083ce93fe29576851410956102'
NOTE=Path(__file__).with_name('wider-cut-normalization-prelock.md')

def marg(l):return l[...,1]-l[...,0]
def gather(a,path):return np.take_along_axis(a,path,axis=1)
def thresholds(pair):
    return np.abs(pair[:,1].astype(float)-pair[:,0])>(1e-4+1e-5*np.maximum(np.abs(pair[:,0]),np.abs(pair[:,1])))
def call_one(m,method,s,al,graph,B):
    inp=graph; n=inp.pins.shape[-1];obs=[];S=[]
    for j,ix in enumerate(torch.arange(len(inp.pins)).split(B)):
        bat=inp.batch(ix);m.eval()
        with torch.no_grad():
            if method=='strm':
                logits,_=m(bat,1)
                obs.append(dict(out=marg(logits).numpy()))
                continue
            inner=m.head.model.inner;level=inner.level
            assert not level.config.descent_wrapper_compile and inner.lm_head.bias is None
            tok=inner.embed_tokens.bind(bat)
            g=torch.Generator().manual_seed(fit.step_rng(s,j));z0=torch.randn((len(tok),n,32),generator=g)
            S.append(hashlib.sha256(z0.numpy().tobytes()).hexdigest())
            real=sys.modules[type(level).__module__]._step_and_project
            observed=[]
            def wrap(v,gg,step,z,active,eps):
                u=(v-step*gg).detach()
                post=real(v,gg,step,z,active,eps)
                # Independent reconstruction of the unmodified branch's actual scale.
                den=u.to(torch.float32).square().mean((1,2),keepdim=True).sqrt().clamp_min(eps)
                assert active is None and torch.equal(post.detach(),u/den)
                observed.append((u,post.detach(),den))
                return post
            plan=net.vendor.SegmentPlan(cycles=1,noise_scale=z0.new_tensor(0.),step_size=z0.new_tensor(al))
            with patch.object(sys.modules[type(level).__module__],'_step_and_project',wrap):
                zz,out,_,_=inner.rollout(z0,{'inputs':tok},plan,noise=[torch.zeros_like(z0)])
            assert len(observed)==1
            u,after,den=observed[0]
            assert torch.equal(zz,after) and torch.equal(out,inner.decode(after))
            obs.append(dict(out=marg(out).numpy(),pre=marg(inner.decode(u)).numpy(),u=u.numpy(),den=den.flatten().numpy()))
    o={k:np.concatenate([q[k] for q in obs],axis=0) for k in obs[0]}
    return o,S

def count(a):
    assert a.ndim==2
    return dict(variable_readouts=int(a.sum()),geometry_with_any=int(a.any(-1).sum()),per_position_counts=a.sum(0).tolist())

def regrade(r,path,h):
    before=r[0]; after=r[1]; detached=path[:,h//2:]
    far=gather(before['out'],detached),gather(after['out'],detached)
    paired=np.stack(far,axis=1)
    out=dict(actual_native_numeric_threshold=count(thresholds(paired)),
             actual_sign_flip=count((far[0]>0)!=(far[1]>0)),
             first_touched_site_change=count(thresholds(np.stack((gather(before['out'],path[:,:1]),gather(after['out'],path[:,:1])),1))),
             max_actual_margin_delta=float(np.abs(far[0]-far[1]).max()))
    raw=dict(detached_native=paired)
    if 'u' not in before:return out,raw
    d0,d1=before['den'],after['den']
    u0=np.take_along_axis(before['u'],detached[...,None],axis=1)
    u1=np.take_along_axis(after['u'],detached[...,None],axis=1)
    a0=gather(before['pre'],detached); a1=gather(after['pre'],detached)
    pre=np.stack((a0,a1),1)
    expected=far[0].astype(np.float64)*(d0[:,None].astype(float)/d1[:,None])
    same_scale=a1.astype(np.float64)/d0[:,None].astype(float)
    scrub=np.stack((far[0],same_scale),1)
    out.update(pre_numeric_threshold=count(thresholds(pre)),
        same_unedited_board_scale_numeric_threshold=count(thresholds(scrub)),
        max_abs_preprojected_latent_delta=float(np.abs(u0-u1).max()),
        max_abs_preprojected_margin_delta=float(np.abs(a0-a1).max()),
        max_abs_error_linear_scale_prediction=float(np.abs(far[1]-expected).max()),
        max_abs_same_scale_margin_residual=float(np.abs(far[0]-same_scale).max()),
        outer_scale_changed_geom=int((d0!=d1).sum()),max_abs_outer_scale_delta=float(np.abs(d0-d1).max()))
    raw.update(detached_before_projection=pre,detached_rescaled_to_base=scrub,denom_base=d0,denom_edit=d1,
      preprojected_u_right_max_by_variable=np.max(np.abs(u0-u1),axis=-1),detached_predicted_scale_margin=expected)
    return out,raw

def go():
    assert sys.platform=='darwin'
    torch.set_num_threads(1)
    assert sha(P/'input-only.json')==SOURCE and sha(D/'every-update/independent-propagation-cold.json')==GATE
    source=read(P/'input-only.json');study={}; t0=time.process_time()
    w.P=P
    guard=ROOT/'artifacts/REG1/conditional-prefix-convergence-fit/serial.lock'
    with (P/'r1-only.lock').open('a') as lock,guard.open('a') as a:
        for fd in (lock,a):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        phys=w.health(30)
        plan=P/'normalization-plan.json'; done=P/'normalization-K1-cold-source.json'
        assert not done.exists()
        spec=dict(source=sha(Path(__file__)),prelock=sha(NOTE),frozen_inputs=SOURCE,old_primary=GATE,one_real_step=True,
                  same_exact_shared_started_tensor=True,source_projection_unchanged=True,one_nice_native_CPU=True)
        if plan.exists():assert read(plan)==spec
        else:put(plan,spec)
        raw_all={}
        with patch.object(net,'unpack',w.unpack),patch.object(net.RawRows,'bind',w.bind):
          for h in w.TABLE:
            ip=P/f'H{h}-cut-inputs.npz';assert sha(ip)==source['proof'][str(h)]['sha']
            with np.load(ip,allow_pickle=False) as t:A,u,k,path=(t[n] for n in ('A','rhs','known','path'))
            assert A.shape==(64,2,h,2*h+2)
            gg={j:[w.graph(A[:,j],u[:,j,i],k) for i in (0,1)] for j in (0,1)}
            for s in w.S:
                keep=[]
                for name in w.N:
                    m,al,wh=w.init_actor(name,s)
                    xx={}
                    for typ,ls in gg.items():
                        two=[];starts=[]
                        for g in ls:
                            val,t=call_one(m,name,s,al,g,w.TABLE[h])
                            two.append(val);starts.append(t)
                        assert starts[0]==starts[1]
                        keep.append(starts[0])
                        mode=('intact','cut')[typ]
                        d,raw=regrade(two,path,h)
                        xx[mode]=d
                        for z,tab in raw.items():raw_all[f'{h}:{name}:{s}:{mode}:{z}']=tab
                    study[f'{h}:{name}:{s}']=dict(sha_w=wh,overlays=xx)
                assert not keep[0] and not keep[1] and keep[2]==keep[3]==keep[4]==keep[5]
            print('E11 K1 native projection split complete for H',h,flush=True)
        raw=P/'normalization-R1-raw.npz'
        assert not raw.exists()
        b.e.npz(raw,**raw_all)
        put(done,dict(all=study,plan=sha(plan),raw=sha(raw),native_K1_only=True,rhs_before_after_both_topologies=True,
                       no_new_model_fit=True,health=phys,proc_CPU=time.process_time()-t0))
    print('K1 exact whole-board scale diagnostic',sha(done),done.stat().st_size,flush=True)
if __name__=='__main__':go()
