#!/usr/bin/env python3
"""Pair the preserved R25 TRAIN/DEV decisions with the public count tables."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
import original_cold_observer as old
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def J(p):return json.loads(p.read_bytes())
def need(x,e):
 if not x:raise ValueError(e)
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--regrade',action='store_true')
 a=a.parse_args()
 x=J(HERE/'MANIFEST.json')
 for p,v in x['local_artifacts'].items():need(sha(HERE/p)==v,p)
 for k,files in x['roles'].items():
  for n,v in files.items():need(sha(HERE/v['path'])==v['sha256'],k+'/'+n)
 if a.regrade:
  bank,_=old.load_bank(HERE/'input')
  table={}
  for n in ('light','attention'):
   with (HERE/'cold'/n/'counts.csv').open() as f:
    for r in csv.DictReader(f):
     q=(r['actor'],int(r['optimizer_steps']),r['role'],int(r['clauses']),r['observed_view'],int(r['eval_K']))
     need(q not in table,'row duplication')
     table[q]=tuple(int(r[k]) for k in ('geometries','exact','clause_hits','clause_denominator','free_hits','free_denominator'))
  words=0
  for key,where in x['roles'].items():
   m,age,role=key.split(':')
   with np.load(HERE/where[f'{role}-fixed-48.npz']['path'],allow_pickle=False) as z:
    for n in old.M:
     p=bank[role][n]; take=old.selected(p['ids'],role,n)
     A,B,P,Y=(p[v][take] for v in ('A','b','known','truth'))
     need(np.array_equal(z[f'm{n}--ids'],p['ids'][take]),'ordered case IDs')
     node=A.nonzero()[2].reshape(48,n,3)
     for i,v in enumerate(old.V):
      k=f'm{n}--{v}-'
      sig=np.unpackbits(z[k+'packed_boards'],axis=-1,bitorder='little',count=81)
      bits=(sig==Y[:,None,:])&(P[:,i,None,:]<0)
      r=[sig[np.arange(48)[:,None,None],np.arange(len(old.K))[None,:,None],node[:,None,:,j]] for j in range(3)]
      rows=(r[0]^r[1]^r[2])==B[:,None,:]
      allok=rows.all(axis=2)
      need(np.array_equal(rows.sum(axis=2),z[k+'sample_clause_counts']) and
           np.array_equal(bits.sum(axis=2),z[k+'sample_free_counts']) and
           np.array_equal(allok,z[k+'exact']) and np.array_equal(allok,(sig==Y[:,None,:]).all(axis=2))
           and ((P[:,i,None,:]<0)|(sig==P[:,i,None,:])).all(),'literal witness or supplied pin disagreement')
      nf=int((P[:,i,:]<0).sum())
      for j,K in enumerate(old.K):
       actual=(48,int(allok[:,j].sum()),int(rows[:,j,:].sum()),48*n,int(bits[:,j,:].sum()),nf)
       need(table.pop((m,int(age),role,n,v,K),None)==actual,'published aggregate count disagrees')
      words+=sig.shape[0]*sig.shape[1]
  need(not table and words==77760,'uncovered recorded outputs')
  print(f'{words:,} words and all 1,620 count rows')
 print('18 native observer role pairs, six frozen data roles, and both existing proof tables verified')
if __name__=='__main__':main()
