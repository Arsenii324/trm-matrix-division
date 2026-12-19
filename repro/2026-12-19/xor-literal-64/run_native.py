#!/usr/bin/env python3
"""Frozen finite n=16, noiseless 3-XOR only; no fit or new optimizer."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import argparse, hashlib, importlib.util, json, os, platform, sys, time
import numpy as np
P=Path(__file__).resolve().parent
AUTHOR_ARCHIVE='SAPFIR-STRM-source-noiseless-16.zip'
ARCH_SHA='6c7a956ba60ef258967ec5123af3bac75f617a735623c2bd81b7a96cc1074179'
SOURCE_SHA='e5dc1aaa4dd939f3f67467162a9cfaec83e84a4c48d431aa8b8862c692900e4c'
SEEDS=(11,29,53);TICKS=(16,21,32,42,63,64,84);NAT=(21,42,63,84);B=16;SITES=slice(1,32,2)
def ds(b):return hashlib.sha256(b).hexdigest()
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atom(p,x):
 tmp=p.with_name(p.name+'.partial')
 assert not p.exists() and not tmp.exists(),p
 with tmp.open('x') as q:json.dump(x,q,indent=2,sort_keys=True,ensure_ascii=False);q.write('\n')
 os.rename(tmp,p)
def npget(z,key):
 with np.load(BytesIO(z.read(key)),allow_pickle=False)as v:return dict(v)
def ts(x):return ds(x.detach().float().cpu().contiguous().numpy().tobytes())
def sample_logits(logits):
 return logits[:,SITES,:].detach()
def setup(seed,archive):
 assert archive.name==AUTHOR_ARCHIVE and sha(archive)==ARCH_SHA
 lock=json.loads((P/'LOCK.json').read_text()); assert sha(P/'run_native.py')==lock['driver_sha256']
 z=ZipFile(archive); mk=json.loads(z.read('manifest.json'))['files']
 for name in ('REPLAY.py','source/train.py','protocol/selected.json'):
  assert sha(P/'reference'/name)==mk[name]==ds(z.read(name)),name
 assert mk['source/train.py']==SOURCE_SHA
 q=npget(z,'data/new.npz');old=npget(z,f'raw/new-{seed}.npz'); w=z.read(f'weights/s{seed}.pt')
 assert ds(w)==mk[f'weights/s{seed}.pt']==str(old['weight_sha'])
 assert np.array_equal(q['ids'],old['ids']) and np.array_equal(q['cell'],old['cell'])
 assert len(q['ids'])==len(set(q['ids']))==432 and np.unique(q['cell'],return_counts=True)[1].tolist()==[48]*9
 assert (q['A'].sum(2)[q['b']>=0]==3).all()
 selected=json.loads(z.read('protocol/selected.json'))['chosen'];assert (selected['arm'],selected['lr'],selected['t'])==('M',.00015,1536)
 spec=importlib.util.spec_from_file_location('xor_original_replay',P/'reference'/'REPLAY.py')
 r=importlib.util.module_from_spec(spec);sys.modules[spec.name]=r;spec.loader.exec_module(r)
 t,n,c,raw=r.native(seed); sd=t.load(BytesIO(w),map_location='cpu',weights_only=True); raw.load_state_dict(sd,strict=True); raw.eval()
 m=raw.model
 assert (c.cycles,c.grad_cycles,c.halt_max_steps,c.vocab_size,c.seq_len,c.hidden_size)==(21,7,16,20,112,64)
 assert (c.mixer,c.lr,c.ema_rate)==('mlp',.00015,.995)
 assert all(p.device.type=='cpu' for p in raw.parameters()) and t.get_num_threads()==t.get_num_interop_threads()==1
 rinfo={'seed':seed,'weight_sha256':ds(w),'archive_sha256':ARCH_SHA,'data_sha256':mk['data/new.npz'],
       'archive_raw_sha256':mk[f'raw/new-{seed}.npz'],'source_sha256':SOURCE_SHA,'selection_sha256':mk['protocol/selected.json'],
       'driver_sha256':lock['driver_sha256'],'train_pin_sha256':mk['protocol/train-lock.json'],
       'optimizer':{'class':'AdamW','chosen_fit_updates':1536,'configured_total_steps':c.steps,'lr':c.lr,'lr_warmup_steps':c.lr_warmup_steps,
                    'beta1':c.beta1,'beta2':c.beta2,'weight_decay':c.weight_decay,'gradient_clip':c.grad_clip,'ema':c.ema_rate},
       'operator':{'mixer':c.mixer,'width':c.hidden_size,'blocks':c.num_layers,'registers':c.puzzle_emb_len,'rate_min':c.rate_min,
                   'readout_max_rate':c.readout_max_rate,'authored_cycles':c.cycles,'authored_grad_cycles':c.grad_cycles,
                   'authored_halt_max':c.halt_max_steps,'raw_input_tokens':c.seq_len,'vocabulary':c.vocab_size,'observation_sites':'1:32:2',
                   'state':'float32','energy_model':False,'fixed_batch':B},
       'pytorch':t.__version__,'torch_git':t.version.git_version,'numpy':np.__version__,'python':sys.version.split()[0],
       'host_machine':platform.machine(),'os':platform.platform(),'threads':[t.get_num_threads(),t.get_num_interop_threads()],
       'architecture':'author STRM, fixed EMA; no optimizer object created','nice':os.nice(0)}
 return t,n,c,m,r.encode(q),q,old,rinfo

def traj(t,n,c,m,X,ticks=TICKS,collect=False):
 # A single already-reset carry. Head calls at tap boundaries do not feed back.
 x=n.to_batch(X,np.zeros_like(X),'cpu')
 ca=m.initial_carry(x)
 st=m.reset_state(ca['state'],ca['halted'])
 assert st[0].dtype==t.float32 and bool((st[1]==1).all())
 e=m.embed(x['inputs'])
 counter=[0]
 def observed(_m,_inp,_out):counter[0]+=1
 h=m.net.register_forward_hook(observed);saved={}
 prev=0;K,G=c.cycles,c.grad_cycles
 t0=time.perf_counter();cpu0=time.process_time()
 try:
  for tick in ticks:
   c.cycles=tick-prev;c.grad_cycles=0 # inference_mode, all steps on exact authored block
   st,logit,q=m.segment(st,e)
   assert counter[0]==tick,(counter[0],tick)
   log=sample_logits(logit); y=log.argmax(dim=-1).cpu().numpy().astype('u1')
   assert bool(t.isfinite(log).all())
   saved[tick]=(y,st[0].clone() if collect else None,log.clone() if collect else None)
   assert st[0].dtype==t.float32 and bool((st[1]==1).all())
   prev=tick
 finally:
  h.remove();c.cycles=K;c.grad_cycles=G
 return saved,time.perf_counter()-t0,time.process_time()-cpu0

def native_fixture(t,n,m,X):
 ca=m.initial_carry(n.to_batch(X,np.zeros_like(X),'cpu'));ba=n.to_batch(X,np.zeros_like(X),'cpu');o={};counter=[0]
 def observed(_m,_i,_o):counter[0]+=1
 h=m.net.register_forward_hook(observed)
 try:
  for i,tick in enumerate(NAT,start=1):
   ca,l,_=m(ca,ba);assert counter[0]==tick and bool((ca['steps']==i).all()) and not bool(ca['halted'].any())
   p=sample_logits(l);o[tick]=(p.argmax(-1).cpu().numpy().astype('u1'),ca['state'][0].clone(),p.clone())
 finally:h.remove()
 return o

def fixture(t,n,c,m,X,old,seed):
 start=time.perf_counter();startcpu=time.process_time();fixed=native_fixture(t,n,m,X)
 # Additional natural taps 42 and 63 are already in the original preregistered TICKS.
 slices,ww,cc=traj(t,n,c,m,X,collect=True)
 comparisons={}
 for k in NAT:
  a,h,log=fixed[k]; b,v,g=slices[k]
  state_equal=bool(t.equal(h,v)); logits_equal=bool(t.equal(log,g)); oa=int((a!=b).sum())
  comparisons[str(k)]={'hidden_equal':state_equal,'full_vocab_at_bit_sites_equal':logits_equal,
   'hidden_float_max_abs':float((h-v).abs().max()),'logit_float_max_abs':float((log.float()-g.float()).abs().max()),
   'native_hidden_sha256':ts(h),'split_hidden_sha256':ts(v),'native_logits_at_bit_sites_sha256':ts(log),
   'split_logits_at_bit_sites_sha256':ts(g),'token_mismatch':oa}
  assert state_equal and logits_equal and oa==0,(k,comparisons[str(k)])
 archive_disagreement={}
 for tick,outer in ((21,1),(84,4)):
  expected=old['native_output_ids'][list(old['depths']).index(outer),:B]; y=slices[tick][0]
  archive_disagreement[str(tick)]={'boards':int((expected!=y).any(1).sum()),'tokens':int((expected!=y).sum()),'denominator_boards':B}
 return {'native_vs_split_same_device':comparisons,'legacy_archived_backend_argmax_mismatches':archive_disagreement,
         'fixture_seconds':time.perf_counter()-start,'fixture_process_cpu_seconds':time.process_time()-startcpu,
         'one_chunked_pass_seconds':ww,'one_chunked_pass_process_cpu_seconds':cc,'seed':seed,'qualification_only_batch_rows':B}

def emit(a):
 start=time.perf_counter();cpu0=time.process_time()
 t,n,c,m,X,q,old,meta=setup(a.seed,a.archive);setup_wall=time.perf_counter()-start;setup_cpu=time.process_time()-cpu0
 with t.inference_mode():
  check=fixture(t,n,c,m,X[:B],old,a.seed); meta['fixture']=check
  print('Native same-Mac fixture exact:',json.dumps(check,sort_keys=True),flush=True)
  if a.qualify:
   atom(P/f'qualification-s{a.seed}.json',meta); return
  result=[];bwall=[];bcpu=[];tstart=time.perf_counter()
  for lo in range(0,len(X),B):
   got,w,cp=traj(t,n,c,m,X[lo:lo+B]); result.append(np.stack([got[j][0]for j in TICKS])); bwall.append(w);bcpu.append(cp)
   if (lo//B+1)%3==0:
    print(f'seed={a.seed} batches={lo//B+1}/{len(X)//B} production-seconds={time.perf_counter()-tstart:.3f}',flush=True)
  y=np.concatenate(result,axis=1)
  assert y.shape==(len(TICKS),432,16) and y.dtype=='uint8' and int(y.max())<c.vocab_size
  xxa={}
  for tick,outer in ((21,1),(84,4)):
   ow=old['native_output_ids'][list(old['depths']).index(outer)];y0=y[TICKS.index(tick)]
   xxa[str(tick)]={'rows':int((ow!=y0).any(1).sum()),'output_tokens':int((ow!=y0).sum()),'N_rows':len(y0),
   'N_print_sites':int(ow.size)}
  raw=P/f'mac-s{a.seed}.npz';tmp=raw.with_name(raw.name+'.partial');assert not raw.exists() and not tmp.exists()
  with tmp.open('xb') as f:np.savez_compressed(f,ids=q['ids'],cell=q['cell'],microsteps=np.array(TICKS,dtype='i2'),
         native_all_vocab_id=y,source_id_array_sha=np.asarray(meta['data_sha256']),checkpoint_sha256=np.asarray(meta['weight_sha256']),
         archive_taps=np.array([21,84],dtype='i2'),native_vs_archived_by_case=np.stack([old['native_output_ids'][list(old['depths']).index(j)]!=y[TICKS.index(21*j)] for j in (1,4)]),
         batch_wall_seconds=np.array(bwall),batch_process_cpu_seconds=np.array(bcpu))
  os.rename(tmp,raw)
 meta.update(result_sha256=sha(raw),native_archived_raw_id_difference=xxa,
             native_batched_block_invocations=27*84,board_block_invocations=432*84,
             fixture_model_batch_calls=168,production_wall_s=time.perf_counter()-tstart,production_timed_batch_s=sum(bwall),
             production_process_cpu_s=sum(bcpu),setup_wall_s=setup_wall,setup_process_cpu_s=setup_cpu,whole_wall_s=time.perf_counter()-start,
             process_cpu_s=time.process_time()-cpu0,row_n=432,required_microsteps=TICKS,batch_size=B)
 atom(P/f'mac-s{a.seed}.json',meta); print('TERMINAL',a.seed,meta['result_sha256'],meta['production_wall_s'],meta['production_process_cpu_s'],xxa,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('seed',type=int,choices=SEEDS);p.add_argument('--qualify',action='store_true');p.add_argument('--archive',type=Path,default=P.parent/AUTHOR_ARCHIVE);emit(p.parse_args())
