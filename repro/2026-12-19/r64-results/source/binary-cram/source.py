from pathlib import Path
import numpy as np,sys,json,hashlib,time,os,fcntl,subprocess,shutil,io,zipfile,math
from common import O,R,sha,read,ah,fe
from propagation import stock,cg
OUT=O/'depth64-fixed5';RAM=Path(__file__).parent;BASE=O.parents[1];floor=100*1024
def stats():
 v=0;ss=set();u=0
 for x in O.rglob('*'):
  if x.is_file()and not x.is_symlink():
   t=x.stat();v+=t.st_blocks*512;k=t.st_dev,t.st_ino
   if k not in ss:ss.add(k);u+=t.st_blocks*512
 return v,u
def gate():
 prog=BASE/'strm-author-clean16/exposure-H16/admission.py';r=subprocess.run([sys.executable,'-B',str(prog),str(O)],capture_output=True,text=True);g=json.loads(r.stdout);n,u=stats();assert r.returncode==0 and min(g['idle_cores'])>1.2 and g['W']-g['W_required']>floor and g['tmp']>(4096+35)*(1<<20)and (17<<20)-n>=floor and u<(18<<20)and shutil.disk_usage(RAM).free>32*(1<<20)
 return dict(central=sha(prog),idle=g['idle_cores'],memory=g['mem'],W=g['W'],W_required=g['W_required'],tmp=g['tmp'],named=n,unique=u,nice=os.getpriority(os.PRIO_PROCESS,0))
def jj(o):return(json.dumps(o,sort_keys=True,separators=(',',':'))+'\n').encode()
def h(b):return hashlib.sha256(b).hexdigest()
def main():
 assert RAM.parent==Path('/dev/shm')and os.getpriority(os.PRIO_PROCESS,0)>=19 and cg.C==2
 st0=gate();t0=time.process_time();tw=time.monotonic();inp=R/'fresh-input.npz';assert sha(inp)==read(R/'FRESH-LOCK.json')['files'][inp.name];x=np.load(inp,allow_pickle=False)['x'];assert x.shape==(2048,10,2)
 rd=OUT/'settings-rule-matched.json';rh=read(rd);tu=np.asarray(rh['tab']).reshape(4,4);assert sha(rd)=='3767b2e5c93de51749fe803bf582412c4465518be23f375f0f7e1a223793139b'and np.array_equal(tu,np.eye(4))and rh['dev_cut']==0
 arms={};arr={};run={};tapesalt=int(np.random.SeedSequence([101,3029]).generate_state(1)[0])
 for sd in tuple(map(int, __import__("os").environ["SAPFIR_FIT_IDS"].split(","))):
  k='cram'+str(sd);p=R/f'DEVLOCK-cram-table-s{sd}.json';a=read(p);arms[k]=dict(tab=a['model']['tab'],cal=a['cal'],cut=a['stock']['cut'],source_lock=sha(p),sd=sd)
 arms['analytic']=dict(tab=tu.tolist(),cal=rh['cal'],cut=rh['dev_cut'],source_lock=sha(rd),sd=0)
 for k,ar in arms.items():
  run[k]={};raw16=None
  for cap in (16,64):
   tc=time.process_time();p,e,fl,sec=stock(x,dict(tab=ar['tab']),ar['cal'],dict(cap=cap,temp=1.),tapesalt);sel=e.argmin(1).astype('u1');cl=e.min(1)<=ar['cut']
   # Native project source recomputes reported energy directly from the returned board. Check recoverable bytes independently.
   re=fe(np.repeat(x,4,0),p.reshape(-1),np.asarray(ar['tab'])).reshape(-1,4);assert np.array_equal(e,re)
   if cap==16:
    raw16=e.copy()
    if ar['sd']:
     old=R/'returns'/f"cram-table-s{ar['sd']}--abs0.npz";oz=np.load(old,allow_pickle=False);assert np.array_equal(p,oz['fresh_stock_101_word'])and np.array_equal(e,oz['fresh_stock_101_score'])and np.array_equal(sel,oz['fresh_stock_101_choose'])and np.array_equal(cl,oz['fresh_stock_101_cls']);oldsha=sha(old)
    else:oldsha=None
   else:assert np.all(e<=raw16+1e-8)
   arr[k+str(cap)]=p;run[k][str(cap)]=dict(word=ah(p),energy=ah(e),selector=ah(sel),decision=ah(cl),stock_source_s=sec,total_cpu_s=time.process_time()-tc,n=2048,chains=4,real_moves=2048*4*cap,flops=fl,old16exact=(bool(ar['sd'])if cap==16 else None),original16=oldsha if cap==16 else None,energy_nondecreasing_violations=int(np.count_nonzero(e>raw16+1e-8)),cut=ar['cut'])
 b=io.BytesIO();np.savez_compressed(b,**arr);raw=b.getvalue();rp=RAM/'sealed-returns.npz';rp.write_bytes(raw);assert h(raw)==sha(rp)
 # Only AFTER returns committed. Separate five-bit offline checker.
 kfile=R/'fresh-key.npz';oldkey=np.load(kfile,allow_pickle=False);sat=oldkey['sat'];phys=oldkey['physical'];tab=np.array([sum(1<<w for w in range(32)if (((w>>(j%5))&1)^(j//5)))for j in range(10)],'u4');mask=np.full(len(x),2**32-1,'u4')
 for c in range(10):mask&=(tab[x[:,c,0]]|tab[x[:,c,1]])
 assert np.array_equal(mask!=0,sat)and sat.sum()==1024
 all5=np.stack([np.any(x%5==j,axis=(1,2))for j in range(5)],1).all(1);ss=np.sort(x,axis=2);v=np.sort((10*ss[:,:,0]+ss[:,:,1]).astype('u1'),axis=1);ten=(v[:,1:]!=v[:,:-1]).all(1);nw=np.array([int(m).bit_count()for m in mask]);groups=dict(all=np.ones(len(x),bool),all5_ten_distinct=all5&ten,unique=nw==1,multiple=nw>=2);reread=np.load(rp,allow_pickle=False);cold={}
 for k,ar in arms.items():
  cold[k]={};previous=None
  for cap in (16,64):
   p=reread[k+str(cap)];a=np.arange(len(x));e=fe(np.repeat(x,4,0),p.reshape(-1),np.asarray(ar['tab'])).reshape(-1,4);s=e.argmin(1).astype('u1');cl=e.min(1)<=ar['cut'];native=run[k][str(cap)];assert (ah(p),ah(e),ah(s),ah(cl))==tuple(native[t]for t in ('word','energy','selector','decision'))
   yes=((mask[:,None]>>p.astype('u4'))&1).astype(bool);w= yes[a,s];pool=yes.any(1);cold[k][str(cap)]={n:dict(n=int(g.sum()),sat=int((g&sat).sum()),first=int((g&yes[:,0]).sum()),pool=int((g&pool).sum()),own=int((g&w).sum()),correct=int((g&(cl==sat)).sum()),TP=int((g&sat&cl).sum()),TN=int((g&~sat&~cl).sum()),lost_rank=int((g&pool&~w).sum())) for n,g in groups.items()}
   if previous is not None:cold[k]['64_vs_16']=dict(own_gained=int((w&~previous[0]).sum()),own_lost=int((~w&previous[0]).sum()),decision_gained=int(((cl==sat)&~previous[1]).sum()),decision_lost=int((~(cl==sat)&previous[1]).sum()))
   previous=(w,cl==sat)
 evid=dict(admit_pre=st0,source=sha(Path(__file__)),native=sha(Path(cg.__file__)),interface=sha(O/'propagation.py'),input=sha(inp),physical_ids=ah(phys),grade_key=sha(kfile),weights=arms,run=run,cold=cold,return_array=sha(rp),true_access_in_emit=0,monotone_incumbent=True,physical_exact_rng_tape=tapesalt,cpu_s=time.process_time()-t0,wall_s=time.monotonic()-tw,host='owner private Linux nice19, single CPU, existing learned/native CRAM and matched analytical unit control',strictly_fixed5x10=True)
 # Lossless word delta: the verified original 16-proposal CRAM files are already held/stored. Only duplicate-free new words plus analytic 16 go into W.
 b=io.BytesIO();np.savez_compressed(b,**{n:v for n,v in arr.items()if n.endswith('64')or n=='analytic16'});pack={'new-words.npz':b.getvalue(),'evidence.json':jj(evid),'source.py':Path(__file__).read_bytes()};b=io.BytesIO()
 with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED)as z:
  for n,data in pack.items():z.writestr(n,data)
 data=b.getvalue();rp2=RAM/'TS05-Cloud-CRAM-outer64-B.zip';rp2.write_bytes(data);n,u=stats();alloc=math.ceil(len(data)/4096)*4096;assert alloc<=48*1024
 if 17*(1<<20)-n-alloc>=floor+4096:
  dest=OUT/rp2.name;assert not dest.exists();dest.write_bytes(data);assert sha(dest)==h(data);where=str(dest)
 else:where=str(rp2)
 g2=gate();print(json.dumps(dict(path=where,bytes=len(data),sha=h(data),counts={k:[cold[k][str(q)]['all']for q in (16,64)]for k in arms},paired={k:cold[k]['64_vs_16']for k in arms},cpu=evid['cpu_s'],after=g2),sort_keys=True))
if __name__=='__main__':
 with (OUT/'.cloud-cram64-short.lease').open('a')as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
