"""Recheck both fixed n24 GraphSTRM studies from public synthetic rows and saved words only."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
def verify():
  m=json.loads((P/'EVIDENCE.json').read_bytes())
  for n,s in m['file_sha256'].items(): assert hashlib.sha256((P/n).read_bytes()).hexdigest()==s,n
  signed={}
  with np.load(P/'literal-words.npz',allow_pickle=False) as ff:
    for key,p in m['groups'].items():
      role=p['role']; caps=list(map(int,ff[key+'-K']))
      assert max(caps)==128 and tuple(sorted(set(caps)))==tuple(caps)
      for M in (36,42,48):
        name=f'{role}-{M}'
        addr=ff[name+'-addr']; rhs=ff[name+'-rhs']; yn=ff[name+'-truth']; pp=ff[name+'-known'];active=ff[name+'-active']
        assert addr.shape==(48,M,3) and np.all(np.diff(addr.astype(int),axis=-1)>0) and np.all(addr<81)
        assert np.all(active.sum(1)==24) and pp.shape==(48,3,81) and np.all(np.isin(rhs,[0,1]))
        assert np.all(active[np.arange(48)[:,None,None],addr]) and np.all(((pp>=0)&active[:,None]).sum(2)==[0,8,16])
        assert np.all((pp<0)|(pp==yn[:,None])) and np.all(np.bitwise_xor.reduce(yn[np.arange(48)[:,None,None],addr],axis=2)==rhs)
        for v in range(3):
          q=np.unpackbits(ff[f'{key}-{M}-{v}'],axis=-1,count=81,bitorder='little');known=pp[:,v]
          assert q.shape==(48,len(caps),81) and np.all((known[:,None]<0)|(q==known[:,None]))
          vals=q[np.arange(48)[:,None,None,None],np.arange(len(caps))[None,:,None,None],addr[:,None]]
          good=np.bitwise_xor.reduce(vals,axis=-1)==rhs[:,None]
          solved=good.all(2);free=known<0
          hit=(q==yn[:,None])&free[:,None]
          assert np.array_equal(solved,(q==yn[:,None]).all(-1))
          for i,k in enumerate(caps):
            signed[key,M,v*8,k]=(int(solved[:,i].sum()),48,int(good[:,i].sum()),48*M,int(hit[:,i].sum()),int(free.sum()))
  with (P/'by-cell.csv').open(newline='') as f:
    rows=list(csv.DictReader(f)); cols=('whole_ok','n_geometry','clauses_hit','clauses_total','free_hit','free_total')
  assert len(rows)==len(signed)
  for a in rows:
    id0=(a['group'],int(a['m']),int(a['pins']),int(a['K']))
    assert signed.pop(id0)==tuple(int(a[k])for k in cols),id0
  assert not signed
  tops={}
  for study,q in m['study_maps'].items():
    look={v:k for k,v in q.items()}; top={}
    for arm in m['study_primary'][study]:
      keys=[k for k,a in q.items()if a==arm]
      n0=[r for r in rows if r['group'] in keys and r['role']=='dev' and int(r['age'])==1280 and int(r['K'])in (32,64,128)]
      assert len(n0)==27
      top[arm]=sum(int(r['whole_ok'])for r in n0)
    assert top==m['study_primary'][study]
    tops[study]=top
  print('PASS',len(rows),'count cells and',len(m['groups']),'unique physical snapshots:',tops)
if __name__=='__main__':verify()
