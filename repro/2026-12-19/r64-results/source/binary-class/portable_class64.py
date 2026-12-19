"""Use the prior VERIFIED class archive's unchanged original EMA tensors to replay actual D64 states. No key/labels. CLI: python -B portable_class64.py extracted_TS05_fixed5_class D64class.zip {strm-archived|ebr-archived|new} seed [32|64|2048]."""
from pathlib import Path
import numpy as np,json,hashlib,sys,ast,types,zipfile,io
def main():
 old=Path(sys.argv[1]).resolve();wp=sys.argv[2];tag=sys.argv[3];sd=int(sys.argv[4]);n=int(sys.argv[5]) if len(sys.argv)>5 else 32
 assert tag in ('strm-archived','ebr-archived','new')and sd in (19,37,73)and n in(32,64,2048)
 sha=lambda b:hashlib.sha256(b).hexdigest();sys.path.insert(0,str(old));import portable_run as o
 prev=o.verify();assert prev['stage']=='class';nat=o.source();T=nat.T
 with zipfile.ZipFile(wp)as z:
  m=json.loads(z.read('MANIFEST.json'));assert m['stage']=='class'and all(sha(z.read(k))==v for k,v in m['hashes'].items())
  key=f'class-{tag}-s{sd}-n2048';meta=json.loads(z.read('receipts/'+key+'.json'));a=np.load(io.BytesIO(z.read('returns/'+key+'.npz')),allow_pickle=False);src=z.read('native-source/class64.py');assert sha(src)==meta['source_sha']
  # Only the unmodified audited native 64 inference routine, not the native filesystem/driver.
  root=ast.parse(src);only=[a for a in root.body if isinstance(a,ast.FunctionDef)and a.name=='infer'];assert len(only)==1
  ns={'np':np,'hashlib':hashlib};exec(compile(ast.Module(body=only,type_ignores=[]),'exact-original-class64.infer','exec'),ns)
  raw=(old/'class-weights'/f'{tag}-s{sd}.pt');assert o.sh(raw)==prev['hashes']['class-weights/'+raw.name]
  ck=T.load(raw,weights_only=True,map_location='cpu');f=ck['f'];c=ck['cfg'];assert ck['complete_checkpoint']==meta['checkpoint']and ck['seed']==sd
  if f=='strm':net=nat.st.Loss(nat.st.STRM(nat.st.Config(**c)))
  else:
   from models.losses import LossHead
   net=LossHead(nat.EnergyReasoner(c),.5)
  net.load_state_dict(ck['weights'],strict=True);st=T.get_rng_state().clone()
  with T.inference_mode(False),T.random.fork_rng(devices=[]),T.enable_grad():
   for mm in net.modules():
    if hasattr(mm,'_ensure_verified'):
     pp=next(mm.parameters());mm._ensure_verified(pp.device,pp.dtype);assert mm._verified
  assert T.equal(T.get_rng_state(),st)
  x=np.load(io.BytesIO(z.read('input.npz')),allow_pickle=False)['x'];ind=np.load(io.BytesIO(z.read('ids.npz')),allow_pickle=False);ids=ind['physical'];ix=np.argsort(ids)[:n];assert np.array_equal(ix,ind['sort_index'][:n]) and np.array_equal(a['physical'],ids)
  u=np.empty((n,10,4),'u1');u[:,:,0]=10;u[:,:,1:3]=x[ix];u[:,:,3]=11;v=np.concatenate([u.reshape(n,40),np.full((n,1),12,'u1')],1);cap=tuple(a['caps'].tolist());aa=types.SimpleNamespace(t=T,r=types.SimpleNamespace(d=types.SimpleNamespace(SegmentPlan=nat.SegmentPlan)))
  with T.random.fork_rng(devices=[]):r,tr=ns['infer'](aa,net,f,c,v,np.arange(n),cap,sd)
  diff={h:int((r[h]!=a['tokens'][j,ix]).sum())for j,h in enumerate(cap)}
  print(json.dumps(dict(tag=key,physical_rows=n,physical_mode='first absolute sorted B positions in original batches of32',per_cap_native_disagreements=diff,torch=str(T.__version__),fixed_checkpoint=ck['complete_checkpoint'],ema_state_file=o.sh(raw),actual_transitions=tr['total_actual_row_transitions'])))
 if any(diff.values()):raise SystemExit('A numerical/backend mismatch is a result, not a byte-identical native reproduction.')
if __name__=='__main__':main()
