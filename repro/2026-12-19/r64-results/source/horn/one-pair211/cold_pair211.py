"""Fixed two existing STRM NEXT seeds/four weights, 40 preselected boards from 20 named programs; no model, tuning or source grader."""
from pathlib import Path
import numpy as np,json,hashlib,sys,gzip,os
O=Path(__file__).resolve().parent;P=O.parent;C=P.parent;I=P/'handback-40-1014';sys.path.insert(0,str(I));import verify as v
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();rd=lambda f:json.loads(Path(f).read_bytes())
def main():
 a=np.load(I/'primary-inputs.npz');i=a['local_ix'];m=a['local_m'];x=a['local_x'];tr=np.stack([v.truth(w)for w in x]);t=tr[:,-1];g={int(id):n for n,id in enumerate(i)};need=(tr[:,0]!=t).any(1);assert len(i)==40 and len(set(m[:,0]))==20
 j={'schema':'Whole/path denominators 40 boards/20 complete named programs, native seed-specific K6 = 40*17*16 bytes; only STRM NEXT, same locked panel; no teacher in primary. Pair order both, left only, right only, neither.', 'inputs_sha256':sha(I/'primary-inputs.npz'),'needs_new':int(need.sum()),'sources':{},'numbers':{},'pairs':{},'source_admissions':{}}
 acc={};paths={}
 for seed in(71,211):
  for rep in('raw','bound'):
   n=f'strm-{rep}-n-{seed}';xx=[];ww=[];p=P/'local'/n;meter=[]
   for stage in('pilot','more'):
    f=p/(stage+'-free.npz');d=rd(f.with_suffix('.json'));assert sha(f)==d['archive'];q=np.load(f);xx.extend(q['ix']);ww.append(q['words']);meter.append(d['work']);j['sources'][f'{n}/{stage}']=d['archive']
   order=np.argsort([g[int(y)]for y in xx]);w=np.concatenate(ww,axis=2)[:,:,order];assert np.array_equal(np.array(xx)[order],i);assert w.shape==(4,17,40,16)
   # Check against native independently saved reverse-order emitter for this exact weight, not the longer runner's claim.
   f=C/'results'/n/'fresh-cold.npz';assert sha(f)==rd(f.with_suffix('.json'))['archive'];orig=np.load(f)['raw_vocab'][:,i];assert np.array_equal(w[0],orig);j['sources'][f'{n}/nativeK6']=sha(f)
   local={};acc[n]={};paths[n]={}
   for k,h in zip((6,16,32,64),w):
    o=(h[-1]==t).all(1);path=(h.transpose(1,0,2)==tr).all((1,2));acc[n][k]=o;paths[n][k]=path;stats=v.assess(h[-1],t,m)
    local[str(k)]={**stats,'path':int(path.sum()),'whole_requiring_new':int((o&need).sum()),'whole_already_closed':int((o&~need).sum()),'natural_whole':int(o[m[:,1]==0].sum()),'natural_n':int((m[:,1]==0).sum())}
   local['K64_work']={'unique_q_alone':16*sum(sum(r['fresh_board_calls_by_k'][-1])for r in meter),'joint_four_micro':sum(r['physical_micro']for r in meter),'whole_path_same_as_K6':int((w[-1]==w[0]).all((0,2)).sum()),'raw_categorical_changes':int((w[-1]!=w[0]).sum())};j['numbers'][n]=local
   if seed==211:j['source_admissions'][n]=rd(O/(n+'-end.json'))
 def pair(l,r):return list(map(int,(sum(l&r),sum(l&~r),sum(~l&r),sum(~l&~r))))
 for seed in(71,211):
  left=f'strm-raw-n-{seed}';right=f'strm-bound-n-{seed}';j['pairs'][str(seed)]={str(k):{'whole':pair(acc[left][k],acc[right][k]),'path':pair(paths[left][k],paths[right][k])}for k in(6,16,32,64)}
  j['pairs'][str(seed)]['raw_K6_vs_K64']=pair(acc[left][6],acc[left][64])
 j['pairs']['raw_K64_s71_vs_s211']=pair(acc['strm-raw-n-71'][64],acc['strm-raw-n-211'][64])
 out=O/'same-40-unforced.json';b=(json.dumps(j,sort_keys=True,indent=2)+'\n').encode()
 if out.exists():assert out.read_bytes()==b
 else:q=O/'.same-40.tmp';q.write_bytes(b);os.replace(q,out)
 for n,h in j['numbers'].items():print(n,[h[str(k)]['whole']for k in(6,16,32,64)],[h[str(k)]['path']for k in(6,16,32,64)],h['64']['whole_requiring_new'],j['needs_new'],h['K64_work'],flush=True)
 print('INDEPENDENT40',j['pairs'],sha(out),flush=True)
if __name__=='__main__':main()
