from pathlib import Path
import numpy as np,json,hashlib,zipfile,io,itertools,sys
E=Path(sys.argv[1] if len(sys.argv)>1 else '.');seeds=(11,29,53);f={};refs={}
def rz(z,k):
 with np.load(io.BytesIO(z.read(k)),allow_pickle=False) as a:return dict(a)
def get(p):
 with np.load(p,allow_pickle=False)as v:return dict(v)
def valid(x,words,encoded=False):
 A=x['A']; b=x['b'];known=x['known'];assert A.shape[1:]==(20,16)
 if encoded:
  words=np.asarray(words);words=words.reshape(len(A),-1);wd=(words[:,:,None].astype('u4')>>np.arange(16))&1
 else:
  wd=np.asarray(words).reshape(len(A),-1,16);assert np.isin(wd,[0,1]).all()
 j=((A.astype('i2')@wd.astype('i2').transpose(0,2,1))%2==b[:,:,None])|(b[:,:,None]<0)
 return j.all(1)&((wd==known[:,None,:])|(known[:,None,:]<0)).all(2)
def ct(v,m):return int(np.count_nonzero(v[m]))
def span(A): # components in presented free variable graph (six nodes, each a disjoint pinned-initialized path)
 rows,k=A;free=list(np.flatnonzero(k<0));ne={int(i):set()for i in free}
 for r in rows:
  idx=[int(i)for i in np.flatnonzero(r)if k[i]<0]
  for i in idx:ne[i].update(idx)
 sizes=[]
 while ne:
  start=next(iter(ne));queue=[start];seen=set()
  while queue:
   u=queue.pop()
   if u not in seen:seen.add(u);queue.extend(ne[u]-seen)
  for v in seen:del ne[v]
  sizes.append(len(seen))
 return max(sizes)
ar=E/'raw-words.zip';z=zipfile.ZipFile(ar)
x=rz(z,'E09/test.npz');N=len(x['ids']);depth=np.array([span((u,v)) for u,v in zip(x['A'],x['known'])]);assert N==1536 and list(np.unique(depth,return_counts=True)[1])==[512]*3
cells={'all':np.full(N,True),**{str(t):depth==t for t in (1,3,6)}};f['E09']={};f['E09meta']={'seedlist':[11,29,53],'cases':{c:int(v.sum())for c,v in cells.items()}}
for fa,route in itertools.product(('strm','ebr'),('dense','masked')):
 for s in seeds:
  tag=f'{fa}-{route}-s{s}';g=rz(z,'E09/'+tag+'.npz');assert np.array_equal(g['ids'],x['ids']);res={}
  for k in ('cap8','mask-toggle','root-cut','nonedge-null'):
   if k in g:res[k]={c:ct(valid(x,g[k],1)[:,0],mm)for c,mm in cells.items()}
  if 'four' in g:
   vv=valid(x,g['four'],1);ix=g['four-energy'].argmin(1)
   for k,v in (('fourfirst',vv[:,0]),('fourlow',vv[np.arange(N),ix]),('fourany',vv.any(1))):res[k]={c:ct(v,mm)for c,mm in cells.items()}
  f['E09'][tag]=res
for s in seeds:
 tag='pins-cram-s'+str(s);g=rz(z,'E09/'+tag+'.npz');assert np.array_equal(g['ids'],x['ids']);f['E09'][tag]={t:{c:ct(valid(x,aa,1)[:,0],mm)for c,mm in cells.items()}for t,aa in g.items()if t!='ids'}
x=rz(z,'E16/bank.npz');m=(x['b']>=0).sum(1);N=len(m);assert N==1152 and (x['known']<0).all() and set(np.unique(m))=={8,14,20}
f['E16']={};f['E16opts']=json.loads(z.read('E16/operator-spec.json'))['chosen'];f['E16dens']=json.loads(z.read('E16/original-cold.json'))['density']
for a,tar,s in itertools.product(('attention','pairs','strm'),('zero-shot','canonical','random-valid'),seeds):
 tag=f'{a}-{tar}-{s}';g=rz(z,'E16/'+tag+'.npz');f['E16'][tag]={}
 for k,op in [('first','primary'),('chosen','selected'),('pool','pool'),('chosen_pool','chosen_pool')]:
  if op not in g:continue
  vv=valid(x,g[op],1).any(1);f['E16'][tag][k]={str(v):ct(vv,m==v)for v in (8,14,20)}
j=json.loads((E/'expected.json').read_bytes())['facts'];assert f['E09']==j['E09'];assert f['E16']==j['E16'];print('PASS: E09 and E16, all case-level words, six grouped test conditions, 1,536 and 1,152 real formula rows; E09 and E16 tables exactly equal.')
