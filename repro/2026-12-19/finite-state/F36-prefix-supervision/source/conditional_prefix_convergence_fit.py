"""Matched ordinary finite trace training with defined auxiliary convergence scopes."""
from pathlib import Path
from contextlib import contextmanager, ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import patch
import argparse, copy, fcntl, os, time
import numpy as np
import prefix_query_exposure_fit as query
from conditional_observation_candidate import D as PREV, DYNAMIC, install
from conditional_objective_causal_path import train as one_actual, D as DONE
from separate_score import OUT,T,reg,storage,need
D=OUT/'conditional-prefix-convergence-fit'; MARK=(160,320,480,640);BLOCK=80;START=2560;SEEDS=(29,53)
MODES=('whole-.5','prefix-.5','off-0.')

def cutoff():
 t=time.localtime();return t.tm_hour!=8 or t.tm_min>=12

def guard(b):
 need(not (D/'PAUSE').exists() and not (OUT/'PAUSE').exists(),'local or owner hold at actual committed update')
 need(sum(f.stat().st_blocks*512 for f in D.rglob('*') if f.is_file())<48*(1<<20),'private scientific checkpoint budget')
 return storage.guard(cpu=b)

@contextmanager
def prefix_measurement(net):
 inner=net.model.inner;m=net.model;original=m.forward; native=inner.convergence_logit; tally=[]
 def run(*a,**kw):
  q=kw['batch'];L=q['labels']!=-100;need(L.ndim==2 and T.isin(q['inputs'][:,0],T.tensor([3,4],device=L.device)).all() and (L.sum(1)>0).all() and (~L[:,0]).all(),'not a graded contiguous finite trace prefix')
  n=L.sum(1); ok=T.arange(L.shape[1],device=L.device)[None,:]<=n[:,None];need(T.equal(ok[:,1:],L[:,1:]) and ((q['inputs']!=0)|~ok).all(),'invalid actual prefix convergence denominator mask')
  def score(moves):
   need(moves and all(y.shape==z.shape and y.shape[:2]==L.shape for y,z in moves),'unexpected native physical convergence paths')
   tally.append(len(moves));return native([(y.masked_fill(~ok[...,None],0.),z.masked_fill(~ok[...,None],0.)) for y,z in moves])
  with patch.object(inner,'convergence_logit',score):return original(*a,**kw)
 with patch.object(m,'forward',run):yield tally
 need(tally and all(v>0 for v in tally),'changed metric never used by actual train graph')

def initial(s):
 p=PREV/f's{s}';g=p/'resume.pt';h=p/f'{DYNAMIC}-640.pt';a=T.load(g,map_location='cpu',weights_only=True);b=T.load(h,map_location='cpu',weights_only=True);d=storage.read(p/'complete.json')
 need(a['step']==640==b['step'] and d['plan']==a['plan']==b['plan'] and d['models'][DYNAMIC]['checkpoints']['640']==storage.sha(h) and query.warm.exact(a['weights'][DYNAMIC],b['weights']),'not the frozen third-stage actor and Adam moments')
 return dict(model=a['weights'][DYNAMIC],opt=a['optimizer'][DYNAMIC],resume=storage.sha(g),weights=storage.sha(h),complete=storage.sha(p/'complete.json'))

def calibrate(s,a,p,xx,yy,w):
 out={};i=START+1
 for c in MODES:
  rows=[]
  for k in ('true-tail','independent-tail'):
   m,o=query.warm.new_model(p,s);st=prefix_measurement(m) if c=='prefix-.5' else nullcontext(None)
   with st as calls:r=one_actual(m,o,xx,yy,i,a,k,w,DYNAMIC,(0. if c=='off-0.' else .5))
   rows.append((r,calls))
  (x,moves),(y,moves1)=rows;d0=float((x['grad']-y['grad']).norm());d1=float((x['delta']-y['delta']).norm());d2=float((x['all_convergence']-y['all_convergence']).abs().max());b=float((x['prefix_logits']-y['prefix_logits']).norm())
  need(b==0. and T.equal(x['rng'],y['rng']) and moves==moves1 and x['record']['lm_loss']==y['record']['lm_loss'] and x['record']['aux_loss']==y['record']['aux_loss'],'prefix model or dose not matched')
  if c=='prefix-.5':need(d0==d1==d2==0. and moves is not None,'prefix-only numerical invariance not real')
  if c=='whole-.5':need(d0>.01 and d1>.001 and d2>.01,'original positive control too insensitive')
  if c=='off-0.':need(d0==d1==0. and d2>.01,'BCE removed from wrong place')
  out[c]=dict(gradient_L2=d0,Adam_step_L2=d1,ce_prefix_move=b,convergence_max=d2,native_move_count=moves,actual_prefix_loss=x['record'],norm_before_clip=x['pre_clip'])
 return out

def main(confirmed_restart):
 T.set_num_threads(1);need((DONE/'complete.json').is_file() and (confirmed_restart or not cutoff()),'no real F35 control or new run close to power-off');ad=guard(True);D.mkdir(mode=0o700,parents=True,exist_ok=True)
 d,key=reg.prepare();x=T.from_numpy(d['train']['x'].reshape(-1,33));y=T.from_numpy(d['train']['y'].reshape(-1,33));n=np.asarray([(x.numpy()[:,1:]==n).sum() for n in range(5,9)]);w=n/n.sum();f=query.prefix_step_factory(Path(reg.HERE)/'train_trace.py');
 with (D/'serial.lock').open('a') as lock:
  fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);need(not (D/'complete.json').exists(),'already sealed original fit')
  summary={}
  for s in SEEDS:
   if not confirmed_restart and cutoff():return
   p=initial(s);a=SimpleNamespace(seed=s,alpha=64.,lr=.003,conv=.5,cycles=8,width=32,sigma=.05,onset=1);z=D/f's{s}';z.mkdir(mode=0o700,exist_ok=True)
   plan=dict(code=storage.sha(Path(__file__)),protocol=storage.sha(Path(__file__).with_name('conditional-prefix-convergence-fit.md')),F35=storage.sha(DONE/'complete.json'),
    frozen_parent={k:p[k] for k in ('resume','weights','complete')},data=key,literal_input='true-tail',drop_new_native_Codex=True,scope_choices=list(MODES),labels_no_test=True,marks=list(MARK),start_global_cursor=START,block=BLOCK)
   cp=z/'resume.pt';q=z/'plan.json';c=z/'calibration.json';o=z/'complete.json'
   if c.exists():plan['cal']=storage.sha(c)
   else:storage.put(c,calibrate(s,a,p,x,y,w));plan['cal']=storage.sha(c)
   if q.exists():need(storage.read(q)==plan,'locked physical scope or scientific recipe moved')
   else:storage.put(q,plan)
   h=storage.sha(q)
   if o.exists():
    rr=storage.read(o);need(rr['plan']==h and rr['resume']==storage.sha(cp),'existing arm lost terminal proof');summary[s]=storage.sha(o);continue
   nets={k:query.warm.new_model(p,s) for k in MODES};U=0;elapsed=dict.fromkeys(MODES,0.);labels=dict.fromkeys(MODES,0);logs={k:[] for k in MODES};counts=dict.fromkeys(MODES,0)
   if cp.exists():
    v=T.load(cp,map_location='cpu',weights_only=True);U=v['update'];need(v['plan']==h and U%BLOCK==0 and 0<U<=max(MARK),'previous exact fit cursor invalid');elapsed=v['elapsed'];labels=v['labels'];logs=v['logs'];counts=v['counts'];
    for k,(m,o0) in nets.items(): m.load_state_dict(v['weights'][k],strict=True);o0.load_state_dict(copy.deepcopy(v['optimizer'][k]));need(query.warm.exact(o0.state_dict(),v['optimizer'][k]),'wrong resumed AdamW')
   last_check=time.monotonic()
   for u in range(U+1,max(MARK)+1):
    if u%BLOCK==1 and not confirmed_restart and cutoff():return
    order=MODES[u%3:]+MODES[:u%3]; same=None;stepnote={}
    for k in order:
     m,o0=nets[k];m.convergence_loss_weight=0. if k=='off-0.' else .5;t=time.process_time()
     with ExitStack() as stack:
      tally=stack.enter_context(install(m,DYNAMIC)); native_extra=stack.enter_context(prefix_measurement(m)) if k=='prefix-.5' else None; loss,properties=f(m,o0,x,y,START+u,a,'true-tail',w);g=query.warm.optimize(m,o0,loss)
     r=T.random.get_rng_state(); f0=properties['query'];n=properties['total_target_sites'];size=sum(tally.values()); proof=(r,f0,n,size)
     if same is None:same=proof
     else:need(T.equal(r,same[0]) and np.array_equal(f0,same[1]) and (n,size)==same[2:],'same updates differ in exposure/RNG or physical calls')
     need(native_extra or k!='prefix-.5','prefix conditional loss never exercised')
     elapsed[k]+=time.process_time()-t; labels[k]+=n;counts[k]+=size;stepnote[k]=dict(last_loss=float(loss.detach()),pre_clip=g,actual_cpu=elapsed[k],labels=labels[k],calls=counts[k],u=u)
    if u%BLOCK:continue
    for k,(m,o0) in nets.items():
     logs[k].append(stepnote[k]);b=z/f'{k}-{u}.pt'
     if u in MARK:
      if b.exists():
       v=T.load(b,map_location='cpu',weights_only=True);need(v['plan']==h and v['step']==u and query.warm.exact(v['weights'],m.state_dict()),'incomplete old committed arm did not exactly replay')
      else:storage.atomic_t(b,dict(plan=h,step=u,weights=m.state_dict()))
    storage.atomic_t(cp,dict(plan=h,update=u,weights={k:m.state_dict() for k,(m,_) in nets.items()},optimizer={k:o0.state_dict() for k,(_,o0) in nets.items()},elapsed=elapsed,labels=labels,logs=logs,counts=counts));storage.put(z/'active.json',dict(u=u,pid=os.getpid(),epoch=time.time(),actual_training_process_CPU=elapsed,admission=ad))
    print(s,u,elapsed,flush=True);guard(False)
    if time.monotonic()-last_check>=50:ad=guard(True);last_check=time.monotonic()
   m0={k:{str(u):storage.sha(z/f'{k}-{u}.pt') for u in MARK} for k in MODES};storage.put(o,dict(plan=h,resume=storage.sha(cp),actual_fits=m0,labels=labels,calls=counts,training_CPU=elapsed));summary[s]=storage.sha(o)
  storage.put(D/'complete.json',dict(results=summary,all_registered_arms=True,not_scoring_any_held=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--confirmed-after-reconnect',action='store_true');w=p.parse_args();main(w.confirmed_after_reconnect)
