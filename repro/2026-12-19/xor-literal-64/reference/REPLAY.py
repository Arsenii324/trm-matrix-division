"""Portable fixed 16-variable noiseless GF(2) benchmark. Default = independent raw grade, --model = native replay. No unrelated data/solver supported."""
from pathlib import Path
import json,argparse,hashlib,sys,numpy as np
P=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text())
def checked():
 h=js(P/'manifest.json')
 for path,s in h['files'].items():assert sha(P/path)==s,path
def fields(s):return dict(np.load(P/'data'/f'{s}.npz'))
def encode(x):
 A,b,k=x['A'],x['b'],x['known'];assert A.shape==(len(k),20,16) and k.shape[1]==16 and ((A.sum(2)==3)==(b>=0)).all()
 raw=np.zeros((len(k),112),np.int32);raw[:,:32:2]=np.arange(4,20);raw[:,1:32:2]=np.where(k<0,1,k+2)
 for i in range(len(k)):
  for j in np.flatnonzero(b[i]>=0):
   pos=32+4*j;raw[i,pos:pos+3]=4+np.flatnonzero(A[i,j]);raw[i,pos+3]=2+b[i,j]
 return raw
def gold():
 rec=js(P/'protocol'/'grade-receipt.json');allres={}
 for sp in ('shared','new'):
  q=fields(sp);A,b,k=q['A'],q['b'],q['known'];assert len(k)==432; rr=[]
  for s in (11,29,53):
   file=P/'raw'/f'{sp}-{s}.npz';z=np.load(file);assert np.array_equal(q['ids'],z['ids']);temp=[]
   for rows,dep in zip(z['native_output_ids'],z['depths']):
    emitted=rows.astype('i2')-2;out={}
    for nm,vals in [('raw',emitted),('copy',np.where(k<0,emitted,k))]:
     binary=np.isin(vals,[0,1]);eq=((A*np.where(binary,vals,0)[:,None,:]).sum(2)%2)==b;legalrow=(((A>0)&(~binary[:,None,:])).sum(2)==0)&eq
     ok=binary.all(1)&((k<0)|(k==vals)).all(1)&(legalrow|(b<0)).all(1);out[nm]=int(ok.sum())
    src=next(k for k in rec['scores']if k['split']==sp and k['seed']==s and k['d']==dep and k['cell']=='all');assert src['exact']==out['copy'];temp.append([int(dep),out])
   rr.append(temp[-1][1])
  allres[sp]=rr
 print('independent all eight depth/split tables x three seeds checked; depth16',json.dumps(allres))
def native(s):
 import torch as t
 sys.path.insert(0,str(P/'source'));import train as nt
 t.set_num_threads(1);t.set_num_interop_threads(1);t.manual_seed(s)
 sel=js(P/'protocol'/'selected.json')['chosen'];c=nt.Config(**(nt.PRESETS['sudoku','strm']|dict(task='fixed_clean_16_xor',hidden_size=64,num_heads=4,num_layers=2,puzzle_emb_len=16,vocab_size=20,seq_len=112,steps=3072,lr=sel['lr'],global_batch_size=16,micro_batch_size=16,lr_warmup_steps=154,ema_rate=.995,compile=False,seed=s)));raw=nt.Loss(nt.STRM(c));return t,nt,c,raw
def replay(sp,seed,maxrows):
 t,nt,c,raw=native(seed);q=fields(sp);v=encode(q);sd=t.load(P/'weights'/f's{seed}.pt',map_location='cpu',weights_only=True);raw.load_state_dict(sd,strict=True);raw.eval();dst=np.load(P/'raw'/f'{sp}-{seed}.npz')['native_output_ids'];n=len(v) if not maxrows else min(maxrows,len(v));assert n%16==0
 with t.inference_mode():
  for j in range(0,n,16):
   X=v[j:j+16];ba=nt.to_batch(X,np.zeros_like(X),'cpu');ca=raw.model.initial_carry(ba)
   for step in range(1,17):
    ca,logit,_=raw.model(ca,ba)
    if step in (1,4,8,16):
     y=logit[:,1:32:2].argmax(-1).cpu().numpy();assert np.array_equal(y,dst[(1,4,8,16).index(step),j:j+16]),(j,step)
 print('native all-vocabulary prediction replay exact:',sp,seed,n,'boards at 1/4/8/16 original max-applications')
def retrain(seed):
 t,nt,c,model=native(seed);q=fields('train');X=encode(q);z=np.load(P/'data/train-label.npz');can=z['canonical'];lab=np.zeros_like(X);bits=((can[:,None].astype('u4')>>np.arange(16))&1).astype('i4');lab[:,1:32:2]=np.where(q['known']<0,2+bits,0);stream=nt.train_batches(dict(inputs=X,labels=lab,group_indices=np.arange(len(X)+1)),16,seed,'cpu');params=list(model.parameters());opt=t.optim.AdamW([dict(params=[p for p in params if p.dim()>=2],weight_decay=c.weight_decay),dict(params=[p for p in params if p.dim()<2],weight_decay=0)],lr=c.lr,betas=(c.beta1,c.beta2));ema=nt.EMA(model,c.ema_rate);carry=None;model.train()
 for i in range(1,1537):
  b=next(stream);carry=carry if carry is not None else model.initial_carry(b);carry,loss,_,_=model(carry,b);(loss/16).backward();t.nn.utils.clip_grad_norm_(params,c.grad_clip,error_if_nonfinite=True)
  for gp in opt.param_groups:gp['lr']=nt.lr_at(i,c)
  opt.step();opt.zero_grad();ema.update(model)
 with ema.applied(model):
  expected=t.load(P/'weights'/f's{seed}.pt',map_location='cpu',weights_only=True);assert expected.keys()==model.state_dict().keys();diff=max(float((model.state_dict()[k].float()-expected[k].float()).abs().max())for k in expected);assert diff==0,(seed,diff)
 print('selected 1536-update training replay: identical all EMA weights',seed)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',choices=['new','shared']);p.add_argument('--seed',type=int,choices=[11,29,53],default=11);p.add_argument('--rows',type=int,default=16);p.add_argument('--retrain',action='store_true');a=p.parse_args();checked();gold()
 if a.model:replay(a.model,a.seed,a.rows)
 if a.retrain:retrain(a.seed)
