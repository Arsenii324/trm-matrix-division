"""One actual source update, no checkpoint mutation or held data."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib, os, time, fcntl
import numpy as np
import prefix_query_exposure_fit as query
from conditional_observation_candidate import D as COND, DYNAMIC, install
from conditional_width_transfer_grade import STOCK
from separate_score import OUT,T,reg,storage,need
D=OUT/'conditional-objective-causal-path'; P=D/'plan.json'; END=D/'complete.json'; SEEDS=(29,53); STEPS=(2561,2562); W=(.5,0.)
TOUCH=OUT/'conditional-width-depth-64'/'independent-cold-proof.json'; THIRD=OUT/'conditional-third-seed'/'independent-cold-proof.json'

def group(p):
 return b''.join(v.detach().numpy().tobytes() for v in p)

def norm0(v):
 return (float(v.abs().max()),float(v.double().norm()))

def train(net,opt,x,y,i,a,edit,prob,mode,w):
 net.train(); net.convergence_loss_weight=w
 idx=T.from_numpy(np.random.default_rng(20261219013600+a.seed*100000+i).choice(len(x),size=reg.BATCH,replace=False)); T.manual_seed(26121930+a.seed*100000+i)
 net.model.config.training_noise_scale=(a.sigma if i>=a.onset else .05)
 q,r=query.transform(x[idx],y[idx],idx,i,a.seed,edit,prob); opt.zero_grad(set_to_none=True); logged={}
 def tap(outputs,metrics,logits,convergence,graded_states,current_data):
  real_native(outputs,metrics,logits,convergence,graded_states,current_data)
  need(not logged and T.equal(current_data['labels'],q['labels']),'native loss call or supervised mask diverged')
  mask=q['labels']!=-100; logged.update(prefix_logits=logits[mask].detach().clone(), prefix_graded=[s[mask].detach().clone() for s in graded_states], all_convergence=convergence.detach().clone())
 real_native=net.model._training_losses
 from contextlib import nullcontext
 mgr=install(net,mode) if mode==DYNAMIC else nullcontext(None)
 with mgr as tally,patch.object(net.model,'_training_losses',tap):
  carry,loss,stats,_,halted=net([],batch=q,carry=net.initial_carry(q)); loss=loss/reg.BATCH
  need(T.isfinite(loss) and halted and logged and len(logged['prefix_graded'])==4==net.model.config.grad_cycles,'source CE and whole-row convergence actually exercised under fixed halt')
  loss.backward(); pars=list(net.named_parameters());
  grad=T.cat([(p.grad if p.grad is not None else T.zeros_like(p)).flatten() for _,p in pars]);
  offsets=[(name,p.numel()) for name,p in pars]
  old=[p.detach().clone() for _,p in pars]; pre_clip=T.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True); opt.step()
  delta=T.cat([(p.detach()-b).flatten() for (_,p),b in zip(pars,old,strict=True)])
 rec={k:float(stats[k])/reg.BATCH for k in ('lm_loss','convergence_loss','aux_loss','total_loss')}
 return dict(record=rec,grad=grad,delta=delta,params=offsets,rng=T.random.get_rng_state().clone(), q=q,info=r, pre_clip=float(pre_clip),tally=dict(tally) if tally is not None else None, **logged)

def reproduce(s,k,fac):
 x,y,i,args,prob,ck=fac; parent=dict(model=ck['weights'][k],opt=ck['optimizer'][k]); A={}
 for w in W:
  for edit in ('true-tail','independent-tail'):
   m,o=query.warm.new_model(parent,s); A[w,edit]=train(m,o,x,y,i,args,edit,prob,k,w)
 m,o=query.warm.new_model(parent,s); b=train(m,o,x,y,i,args,'true-tail',prob,k,.5); p=A[.5,'true-tail']; z=A[.5,'independent-tail'];
 need(all(T.equal(p[k],b[k]) for k in ('grad','delta','rng','prefix_logits','all_convergence')) and p['record']==b['record'],'same forward and optimizer did not repeat exactly')
 q0,q1=p['q'],z['q']; edit=q0['inputs']!=q1['inputs']; col=T.arange(33).view(1,-1)
 need(T.equal(q0['labels'],q1['labels']) and T.equal(q0['inputs']!=0,q1['inputs']!=0) and edit.any() and ((~edit)|(col>T.from_numpy(p['info']['query'])[:,None])).all(), 'experimental data comparison altered useful information or no effect possible')
 learn={}; all_g={}; all_d={}
 for w in W:
  a,b=A[w,'true-tail'],A[w,'independent-tail'];need(T.equal(a['rng'],p['rng']) and T.equal(b['rng'],p['rng']) and a['tally']==b['tally']==p['tally'] and a['params']==b['params'],'actual draw/primal or parameter vector differed')
  for name,k0 in [('true-tail','true-tail'),('independent-tail','independent-tail')]:
   t=A[w,name];o=A[.5,k0];need(T.equal(t['prefix_logits'],o['prefix_logits']) and T.equal(t['all_convergence'],o['all_convergence']) and all(t['record'][l]==o['record'][l] for l in ('lm_loss','convergence_loss','aux_loss')),'removing only convergence weight changed the forward or loss component')
  l=a['grad']-b['grad'];f=a['delta']-b['delta']; n=a['all_convergence']-b['all_convergence']; all_g[w]=l;all_d[w]=f
  grad_acc={}; off=0
  for name,num in a['params']:
   g=l[off:off+num];off+=num;grad_acc[name]=norm0(g)
  learn[str(w)]=dict(total_rows=len(q0['labels']),changed_after_sites=int(edit.sum()),supervised_sites=int((q0['labels']!=-100).sum()),
   prefix_logits_max=norm0(a['prefix_logits']-b['prefix_logits'])[0], each_graded_state_max=[norm0(j-l)[0] for j,l in zip(a['prefix_graded'],b['prefix_graded'],strict=True)],
   convergence_logit_max=norm0(n)[0], the_loss0=a['record'], the_loss1=b['record'], native_call_count=a['tally'], matched_final_draw=hashlib.sha256(group([a['rng']])).hexdigest(),
   raw_grad_diff_max_l2=norm0(l), native_update_diff_max_l2=norm0(f), native_update_true_max_l2=norm0(a['delta']), raw_grad_true_max_l2=norm0(a['grad']),
   raw_gradient_before_clip=[a['pre_clip'],b['pre_clip']], largest_parameter_gradient_diffs=sorted(grad_acc.items(),key=lambda z:-z[1][1])[:6])
 # Difference in α across the same two forwards is independently testable before Adam.
 dd=(A[.5,'true-tail']['grad']-A[0.,'true-tail']['grad'])-(A[.5,'independent-tail']['grad']-A[0.,'independent-tail']['grad'])
 rem=all_g[.5]-all_g[0.]-dd
 need(norm0(rem)[0]<1e-6,'finite numerical arithmetic or per-run coefficient polluted linear gradient decomposition')
 return dict(components=learn, exact_self_repeat=True, closed_algebra_grad_residual_max=norm0(rem)[0])

def main():
 T.set_num_threads(1);need(TOUCH.is_file() and THIRD.is_file() and not (OUT/'PAUSE').exists() and time.localtime().tm_hour==8 and time.localtime().tm_min<8,'only admitted after actual prior cold close or must be reviewed after reconnect');ad=storage.guard(cpu=True)
 d,key=reg.prepare();x=T.from_numpy(d['train']['x'].reshape(-1,33));y=T.from_numpy(d['train']['y'].reshape(-1,33));c=np.asarray([(x.numpy()[:,1:]==n).sum() for n in range(5,9)],dtype=np.int64);w=c/c.sum()
 D.mkdir(mode=0o700,parents=True,exist_ok=True)
 order=(DYNAMIC,STOCK); refs={}
 for s in SEEDS:
  for k in order:
   z=COND/f's{s}' if k==DYNAMIC else query.D/f's{s}';refs[str(s),k]=z
 config=dict(code=storage.sha(Path(__file__)),protocol=storage.sha(Path(__file__).with_name('conditional-objective-causal-path.md')),data=key,source=storage.bypath([Path(reg.HERE)/'train_trace.py',reg.V.SOURCE/'ebr/models/energy.py',reg.V.SOURCE/'ebr/models/losses.py']),exact_fit_resume={f'{s}/{k}':storage.sha(p/'resume.pt') for (s,k),p in refs.items()},previous_actual64=storage.sha(TOUCH),scope='24 rows twice per seed. TRAIN ONLY. fixed Adam moments; no training curve')
 with (D/'serial.lock').open('a') as lock:
  fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);need(not END.exists(),'completed sacred proof')
  if P.exists():need(storage.read(P)==config,'exact causal contrast recipe changed')
  else:storage.put(P,config)
  result={};ts=time.process_time()
  for s in SEEDS:
   a=SimpleNamespace(seed=s,alpha=64.,lr=.003,conv=.5,cycles=8,width=32,sigma=.05,onset=1)
   for k in order:
    mode=k if k==DYNAMIC else 'true-tail';p=refs[str(s),k];ck=T.load(p/'resume.pt',map_location='cpu',weights_only=True);b=T.load(p/f'{mode}-640.pt',map_location='cpu',weights_only=True)
    if k==STOCK:ck={'weights':{k:ck['w'][mode]},'optimizer':{k:ck['o'][mode]},'step':ck['step'],'plan':ck['plan']}
    need(ck['step']==640==b['step'] and ck['plan']==b['plan'] and query.warm.exact(ck['weights'][k],b['weights']),'not the frozen fit+640 and matched Adam checkpoint')
    z={str(i):reproduce(s,k,(x,y,i,a,w,ck)) for i in STEPS};out=D/f'{s}-{k}.json';wrap=dict(plan=storage.sha(P),data=z)
    if out.exists():need(storage.read(out)==wrap,'past source numerical result did not repeat')
    else:storage.put(out,wrap)
    storage.guard(cpu=False);result[f'{s}/{k}']=storage.sha(out)
  storage.put(END,dict(plan=storage.sha(P),result=result,outer_compute_cpu_s=time.process_time()-ts,admission=ad,scope='actual source training sensitivity, no optimization trajectory outside reversible one-call instrument'));print(storage.sha(END),END,flush=True)
if __name__=='__main__':main()
