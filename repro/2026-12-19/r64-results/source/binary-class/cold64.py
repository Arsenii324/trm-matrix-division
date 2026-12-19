"""Independent fixed-five/ten binary D64 byte verifier. CLI: python -B cold64.py path/to/evidence.zip [--json]. NumPy only."""
from pathlib import Path
import numpy as np,zipfile,io,json,hashlib,sys
H=lambda b:hashlib.sha256(b).hexdigest()
SCHEMES={'strm-archived':'STRM','ebr-archived':'EBR-archived','new':'EBR-corrected'}
def cold(fn):
 with zipfile.ZipFile(fn) as Z:
  B=Z.read;J=lambda n:json.loads(B(n));Q=lambda n:np.load(io.BytesIO(B(n)),allow_pickle=False)
  M=J('MANIFEST.json');assert len(Z.namelist())==len(set(Z.namelist()))and set(Z.namelist())==set(M['hashes'])|{'MANIFEST.json'} and all(H(B(k))==v for k,v in M['hashes'].items())
  X=Q('input.npz')['x'];ids=Q('ids.npz')['physical'];Y=Q('key.npz')['sat']
  assert X.shape==(2048,10,2)and np.isin(X,np.arange(10)).all()and(X[:,:,0]%5!=X[:,:,1]%5).all()and len(np.unique(ids))==2048
  # Enumerate 32 words here for independent OFFLINE GRADE ONLY. Neither source model nor proposals called.
  pos=(X%5).astype('i4');sgn=X//5
  def ok(words,n):
   w=np.asarray(words,'i4');assert w.shape[0]==n
   left=((w[:,:,None]>>pos[:n,None,:,0])&1)^sgn[:n,None,:,0];right=((w[:,:,None]>>pos[:n,None,:,1])&1)^sgn[:n,None,:,1];return (left|right).all(axis=2)
  support=ok(np.tile(np.arange(32),(2048,1)),2048);ys=support.any(1);assert ys.sum()==1024 and np.array_equal(ys,Y)
  def grps(n):
   x=X[:n];tot=support[:n].sum(1);rows=np.sort(x,axis=2);v=np.sort(10*rows[:,:,0]+rows[:,:,1],axis=1)
   all5=np.stack([(x%5==j).any(axis=(1,2))for j in range(5)]).all(0);dist=(v[:,1:]!=v[:,:-1]).all(1)
   return dict(all=np.ones(n,bool),all5_active=all5,ten_distinct_signed=dist,all5_ten_distinct=all5&dist,unique=tot==1,multiple=tot>1)
  def rates(n,a,sat,un):
   yy=ys[:n];return dict(n=int(a.sum()),sat=int((a&yy).sum()),unsat=int((a&~yy).sum()),both_correct=int((a&((sat&yy)|(un&~yy))).sum()),tp=int((a&sat&yy).sum()),tn=int((a&un&~yy).sum()),invalid=int((a&~sat&~un).sum()))
  result={};capsref={};cohort={'n':2048,'sat':1024,'unsat':1024,'input_sha':H(B('input.npz')),'physical_id_sha':H(ids.tobytes()),'same_previously_exposed_B':True}
  cohort['subsets']={k:{'n':int(a.sum()),'sat':int((ys&a).sum()),'unsat':int((~ys&a).sum())}for k,a in grps(2048).items()};cohort['fixed_shape']='5 addressable variables; exactly 10 signed binary clauses per row; subgroup all5_active actually contains all five, duplicate clauses need not be absent'
  for tag in M['modes']:
   d=Q('returns/'+tag+'.npz');j=J('receipts/'+tag+'.json');assert j['raw']==M['hashes']['returns/'+tag+'.npz']and j['returned_no_truth']
   n=j['n'];yy=ys[:n];gs=grps(n);row=dict(n=n,cohort={k:{'n':int(a.sum()),'sat':int((a&yy).sum())}for k,a in gs.items()},caps={},paired={});vec={}
   if M['stage']=='class':
    assert n==2048 and np.array_equal(d['physical'],ids)and np.array_equal(d['index'],np.arange(2048));c=d['caps'].tolist();t=d['tokens'];b=j['original_cap'];assert t.shape==(len(c),n)and np.isin(t,np.arange(16)).all()
    old=Q('prior/'+tag+'.npz');assert M['hashes']['prior/'+tag+'.npz']==j['full_source_old_tokens']and np.array_equal(old['physical'],ids);oc=old['caps'].tolist()
    assert all(np.array_equal(old['tokens'][i],t[c.index(x)])for i,x in enumerate(oc))
    r=j['actual_inner'];assert r['total_actual_row_transitions']==n*64 and r['one_start_per_row']and r['independent_restarts']==0 and r['actual_trajectory_length']==64 and all(t['loop_calls']==64 for t in r['actual_block'])
    for h,v in zip(c,t):
     sat=v==13;un=v==14;row['caps'][str(h)]={k:rates(n,a,sat,un)for k,a in gs.items()};vec[h]=(sat&yy)|(un&~yy)
    for h in (16,32,64):
     row['paired'][str(h)]={k:{'gained':int((q&vec[h]&~vec[b]).sum()),'lost':int((q&~vec[h]&vec[b]).sum()),'both_correct':int((q&vec[b]&vec[h]).sum()),'both_wrong':int((q&~vec[b]&~vec[h]).sum())}for k,q in gs.items()}
    row.update(base=b,tag=j['tag'],seed=j['seed'],cpu_s=j['cpu_seconds'],wall_s=j['wall_seconds'],train_steps=j['training_steps'],train_lr=j['lr'],old_caps_exact=oc,trained_checkpoint=j['checkpoint'],source_record_sha=H(B('receipts/'+tag+'.json')))
    md=capsref.setdefault(SCHEMES[j['tag']],{'n':n,'caps':[b,16,32,64],'fit_counts':{},'sat_tp':{},'unsat_tn':{},'invalid':{},'paired_base_to_64':{},'cpu_seconds':{},'wall_seconds':{},'fit_train_steps':j['training_steps'],'fit_train_lr':j['lr'],'one_chain':True,'restarts':0});h=str(j['seed']);cc=md['caps']
    for on,kn in [('fit_counts','both_correct'),('sat_tp','tp'),('unsat_tn','tn'),('invalid','invalid')]:md[on][h]=[row['caps'][str(q)]['all'][kn]for q in cc]
    md['paired_base_to_64'][h]=row['paired']['64']['all'];md['cpu_seconds'][h]=row['cpu_s'];md['wall_seconds'][h]=row['wall_s']
   else:
    c=sorted(int(k.split('_')[0])for k in d.files if k.endswith('_word'));b=min(c);assert c[-1]==64
    old=Q('prior/'+tag+'.npz');assert j['entries'][str(b)]['old_return_check']['old_file']==J('prior/'+tag+'.json')['whole_source_npz'];en=j['entries']
    for h in c:
     m=str(h);w=d[m+'_word'];s=d[m+'_score'];sel=d[m+'_choice'];cl=d[m+'_class'];ar=np.arange(n);e=en[m];assert w.shape==s.shape==(n,4) and np.isin(w,np.arange(32)).all()and np.isfinite(s).all() and np.array_equal(sel,np.argmin(s,1))and np.array_equal(cl,s.min(1)<=e['original_dev_cut']);assert e['outer_moves']==15 and e['chains']==4 and e['trace']['steps']==h
     if h==b:
      assert np.array_equal(w,old['word'])and np.array_equal(sel,old['choose'])and np.array_equal(cl,old['cls'])and np.max(abs(old['score']-s))<=(1e-8 if e['kind']=='table'else 2e-5)
     good=ok(w,n);own=good[ar,sel];pool=good.any(1);assert not np.any(own&~yy);vec[h]=own
     row['caps'][m]={k:dict(**rates(n,a,cl,~cl),first=int((a&good[:,0]).sum()),pool=int((a&pool).sum()),own=int((a&own).sum()),lost_to_rank=int((a&pool&~own).sum()))for k,a in gs.items()}
    row['paired']={k:{'gained':int((q&vec[64]&~vec[b]).sum()),'lost':int((q&~vec[64]&vec[b]).sum())}for k,q in gs.items()};row['base']=b
    if en[str(b)]['kind']=='table':
     # Exact representation-only post hoc: all saved table costs are binary rationals.
     # This cannot generate or rerank a source witness; all blind outputs are already sealed.
     g0=support[:n];nword=np.arange(32,dtype=np.int64)[None,:];row['mathematical_order_offline']={}
     for hh in c:
      tbl=np.array(en[str(hh)]['table'],dtype='f8');rr=[float(t).as_integer_ratio()for t in tbl.flat];den=max(d0 for _,d0 in rr);ivals=[u*(den//d0)for u,d0 in rr];assert max(abs(u)for u in ivals)*10<2**62
      it=np.array(ivals,'i8').reshape(4,4);EE=np.zeros((n,32),'i8')
      for i in range(10):
       l,r=X[:n,i,0].astype('i4'),X[:n,i,1].astype('i4');ci=2*(l//5)+r//5;wi=2*((nword>>(l[:,None]%5))&1)+((nword>>(r[:,None]%5))&1);EE+=it[ci[:,None],wi]
      big=2**62;good=g0;vg=np.where(good,EE,big).min(1);vi=np.where(~good,EE,big).min(1);wm=np.where(good,EE,-big).max(1);vv=ys[:n];row['mathematical_order_offline'][str(hh)]=dict(sat=int(vv.sum()),strict_total_separation=int((vv&(wm<vi)).sum()),has_strict_valid_invalid_inversion=int((vv&(wm>vi)).sum()),at_extreme_tie=int((vv&(wm==vi)).sum()),only_valid_global_min=int((vv&(vg<vi)).sum()),cooptimal_valid_and_invalid=int((vv&(vg==vi)).sum()),only_invalid_global_min=int((vv&(vg>vi)).sum()),common_binary_denominator=int(den),offline_32_assignment_spectra=True)
    row['operator_counts']={str(hh):{k:en[str(hh)][k]for k in ('kind','f','seed','checkpoint','depth','outer_moves','chains','logical_sites_generation','neural_misses_generation','logical_sites_tot','net_misses_total','minibatches_total','generation','rank','materialized_sign_contexts','materialization_time')}for hh in c}
    for hh in c:
     rc=row['operator_counts'][str(hh)];q=rc['materialized_sign_contexts'];rc['source_row_transitions_deployment']=hh*(rc['net_misses_total']+q);rc['source_batched_block_calls_deployment']=hh*(rc['minibatches_total']+int(q>0));rc['outer_sites_total']=rc['chains']*rc['outer_moves']*n;rc['random_start_boards']=rc['chains']*n
   result[tag]=row
  if M['stage']=='class':
   o=Q('palumbo.npz');assert np.array_equal(o['physical'],ids)and np.array_equal(o['tokens'],o['logits'].argmax(-1));t=o['tokens'];ref=rates(2048,np.ones(2048,bool),t==13,t==14)
   return dict(cohort=cohort,methods=capsref,order='columns [original selected H,16,32,64], not chronological when original H=24',primary=True,palumbo=dict(**ref,number_of_nonrecursive_forward_passes=1,latent_steps='not applicable',no_fit_or_restart_here=True),subgroups=result)
  return dict(cohort=cohort,physical_budgets='four chains, fifteen outer site updates, native base vs 64 inner source steps',rows=result)
if __name__=='__main__':
 d=cold(sys.argv[1]);brief={k:v for k,v in d.items()if k not in ('subgroups',)};print(json.dumps(d if '--json'in sys.argv else brief,sort_keys=True,ensure_ascii=False))
