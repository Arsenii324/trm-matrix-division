"""F38 input-only staging: masked training horizon at fixed literal tape/label count.

No model/source runner import, no fit, no held grades, no held dataset generation.
The five explicitly registered enclosing archives contribute literal SHA lists only.
"""
import argparse,fcntl,hashlib,itertools,json,os
from pathlib import Path
import numpy as np

P=Path(__file__).resolve().parents[2]
A=P/'artifacts/REG1'
D=A/'horizon-training-exposure-F38'
PLAN=P/'research/finite-F38-horizon-training-exposure-prelock.md'
EXCLUSIONS=('conditional-objective-fresh','conditional-width-transfer','conditional-all-site-transfer',
            'prefix-query-exposure-fresh','prefix-structural-transfer-registered')
SPLITS={'train':(20261219092311,64,32),'dev':(20261219092312,12,8)}
MODES=('short_spread_K8','long_endpoint_K8','long_spread_K8')
SH=(8,12,14); LH=(24,36,44); K=8; W=65
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
dig=lambda row:hashlib.sha256(bytes(map(int,row))).hexdigest()

def direct(z,start):
 u=start; out=[-100]
 for v in z:
  if v==6:u=1-u
  elif v in(7,8):u=v-7
  else:assert v==5
  out.append(u+1)
 return out

def independent(z,start):
 q=[]
 for k in range(1,len(z)+1):
  a=z[:k]; i=max((i for i,v in enumerate(a) if v in (7,8)),default=-1)
  q.append(1+((start if i<0 else a[i]-7)^((a[i+1:]==6).sum().item()%2)))
 return [-100]+q

def fixtures():
 hashes={};history=set()
 for name in EXCLUSIONS:
  f=A/name/'inputs.npz'
  with np.load(f,allow_pickle=False) as t:v=t['literal_sha'].tolist()
  assert len(v)==len(set(v)) and all(len(k)==64 for k in v)
  history.update(v);hashes[str(f.relative_to(P))]={'sha':H(f),'literal_sha_only_count':len(v)}
 return history,hashes

def geometry(kind,hs,hl,age,j,rng):
 p=(.72,.28) if j%2==0 else(.45,.55)
 a=rng.choice(np.arange(5,7,dtype=np.int16),W-1,p=p)
 early=-1
 if kind==0:
  s=hs-age-1;l=hl-age-1
  assert 0<s<hs<=l<hl and hs-s-1==hl-l-1==age
  if (j//2)%2:
   early=int(rng.integers(s)); a[early]=7+(j//4+1)%2
  a[s]=7+(j//4)%2; a[l]=7+(j//8)%2
  assert np.flatnonzero(a[:hs]>=7)[-1]==s and np.flatnonzero(a[:hl]>=7)[-1]==l
  assert int((a[:hs]>=7).sum())+1==int((a[:hl]>=7).sum())
 else:
  assert age==-1 and (a<7).all()
 return a,early

def lab(hs,hl):
 short=np.rint(np.linspace(1,hs,K)).astype(np.int16)
 endpoint=np.concatenate((short[:-1],np.asarray([hl],np.int16)))
 long=np.rint(np.linspace(1,hl,K)).astype(np.int16)
 result=np.stack((short,endpoint,long))
 assert np.array_equal(result[:,-1],[hs,hl,hl]) and (np.diff(result)>0).all() and (result[:,0]>=1).all()
 assert np.array_equal(short[:-1],endpoint[:-1]) and not np.array_equal(endpoint[:-1],long[:-1])
 return result

def make(role,seen):
 seed,pc,rc=SPLITS[role]; rng=np.random.default_rng(seed); x=[];y=[];cells=[];hashes=[];idx=[]; retry=0
 for hs,hl in itertools.product(SH,LH):
  ages=tuple(a for a in (2,4,6,10) if hs-a-1>0 and hl-a-1>=hs)
  for kind, a, n in [(1,-1,pc)]+[(0,a,rc) for a in ages]:
   for j in range(n):
    for _ in range(1000):
     z,early=geometry(kind,hs,hl,a,j,rng);h=dig(z)
     if h not in seen:break
     retry+=1
    else:raise ValueError('literal exclusion collision bound')
    seen.add(h);hashes.append(h)
    x.append([[3+b,*z] for b in (0,1)])
    yc=np.array([direct(z,b) for b in (0,1)],dtype=np.int16)
    assert np.array_equal(yc,[independent(z,b) for b in (0,1)])
    y.append(yc);idx.append(lab(hs,hl)); cells.append((kind,hs,hl,a,early,j%2))
 a=dict(x=np.asarray(x,np.int16),latent_targets_full=np.asarray(y,np.int16),cells=np.asarray(cells,np.int16),
        supervised_locations=np.asarray(idx,np.int16),latent_words_sha=np.asarray(hashes,dtype='U64'))
 return a,retry

def verify(d):
 x,y,c,site,h=(d[t] for t in ('x','latent_targets_full','cells','supervised_locations','latent_words_sha'))
 n=len(x); assert x.shape==y.shape==(n,2,W) and site.shape==(n,3,K) and (y[...,0]==-100).all()
 assert (x[:,0,0]==3).all() and (x[:,1,0]==4).all() and np.array_equal(x[:,0,1:],x[:,1,1:])
 assert len(set(h.tolist()))==n and all(dig(z)==ident for z,ident in zip(x[:,0,1:],h,strict=True))
 assert np.array_equal(site[:,:,-1],c[:,[1,2,2]])
 assert np.array_equal(site[:,0,:-1],site[:,1,:-1]) and ((site[:,2,:-1]!=site[:,1,:-1]).any(1)).all()
 assert all(np.array_equal(ys,[independent(r,b) for b in (0,1)]) for ys,r in zip(y,x[:,0,1:],strict=True))
 reset=c[:,0]==0
 for qcol in (1,2):
  actual=np.asarray([q-1-max(i for i,op in enumerate(z[:q]) if op>=7) for q,z in zip(c[reset,qcol],x[reset,0,1:],strict=True)])
  assert np.array_equal(actual,c[reset,3])
 assert (x[~reset,:,1:]<7).all()
 return dict(total_program_families=n,literal_start_variants=2*n,
             parity_families=int((~reset).sum()),reset_families=int(reset.sum()),
             primary_arms=list(MODES),supervised_slots_per_example_per_arm=K,
             old_reset_extra_for_long_arm=True,proof_all_literal_oracle_rows=2*n)

def main(check_only):
 assert PLAN.exists()
 D.mkdir(mode=0o700,parents=True,exist_ok=True)
 with (D/'inputs.lock').open('a') as lock:
  fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  seen,prior=fixtures(); p=D/'input-only.json'; original=p.read_bytes() if check_only else None
  report={}
  for role in ('train','dev'):
   d,retry=make(role,seen); stat=verify(d);f=D/f'{role}.npz'
   if check_only:
    with np.load(f,allow_pickle=False) as v:assert set(v.files)==set(d) and all(np.array_equal(v[k],t) for k,t in d.items())
   else:
    assert not p.exists() and not f.exists()
    t=f.with_suffix('.partial')
    with t.open('xb') as w:np.savez_compressed(w,**d);w.flush();os.fsync(w.fileno())
    t.replace(f)
   report[role]=stat|dict(artifact_sha=H(f),literal_rejections=retry,frozen_rng_seed=SPLITS[role][0])
  r=dict(plan_sha=H(PLAN),source_sha=H(Path(__file__)),literal_history_fingerprints=prior,across_splits_literal_overlap=0,
         targets='complete true trace stored as reference; each registered arm trains only K selected locations incl. exact requested endpoint',
         fits_or_predictions=False,held_score_access=False,opened_archive_fields_only=['literal_sha'],
         generated_not_confirmatory_holdout=True,proof=report)
  blob=(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
  if check_only:assert blob==original
  else:
   with p.open('xb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
  print(H(p),report,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');main(p.parse_args().check_only)
