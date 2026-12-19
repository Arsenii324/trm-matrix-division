"""Prespecified equal-new-training-draw supplement, no additional fits."""
import argparse,fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import release as z
import train as t
import cold_held as cold
from bench_bank import check,read,sha,put,savez,HSET
OUT=t.OUT; CAP=(32,64,128); MAIN=z.K
PROTOCOL=Path(__file__).with_name('exposure192.md')
LOCK=OUT/'exposure192-selection.json'
FOLDER=OUT/'exposure192'
def selection():
    z.no_hold()
    d=z.fits()
    td=OUT/'draft.json'
    result={}
    for a,info in d['fit_choices'].items():
        p=info['profile']
        seed11=read(z.out(a,p,11)/'dev-192.json')
        w=max(z.p_values(seed11),key=lambda q:q['score'])
        runs={}
        for s in z.SEEDS:
            f=z.out(a,p,s)/'dev-192.json'
            g=read(f);q=OUT/g['checkpoint']
            check(sha(q)==g['model_sha'] and g['train_receipt']['examples']=={'12':512,'24':512,'64':512},'not common 1536 added draws')
            runs[str(s)]=dict(checkpoint=g['checkpoint'],sha=sha(q),cpu=g['train_receipt']['cpu_s'],dev_sha=sha(f))
        result[a]=dict(profile=p,updates=192,alpha_multiplier=w['alpha_multiplier'],weights=runs,
                       score_at64=w['score'][0],relation_to_primary_updates=info['updates'])
    entry=dict(protocol=sha(PROTOCOL),source=sha(Path(__file__)),draft_sha=sha(td),families=result,caps=CAP,
               registered_before_final_data=True,assuming_equal_work_is_prohibited=True)
    if LOCK.is_file():
        check(read(LOCK)==entry|{'caps':list(CAP)},'prelocked equal-exposure config changed')
    else:put(LOCK,entry)
    print('equal-exposure 192 seal',sha(LOCK),flush=True)
def grade(s):
    torch.set_num_threads(1)
    cfg=read(LOCK); expiry=read(OUT/'selection.json')
    check(cfg['source']==sha(Path(__file__)) and cfg['protocol']==sha(PROTOCOL) and cfg['draft_sha']==expiry['draft_sha'],
          'equal-exposure release unbound')
    check(read(OUT/'data/held-receipt.json')['selector_sha']==sha(OUT/'selection.json'),'held lock absent')
    d=t.role('held')
    FOLDER.mkdir(exist_ok=True)
    cohort={}; labels={}
    for h in HSET:
        rows=d[h]
        site,truth=cold.qualify(rows,h,len(rows['A']),f'matched192-H{h}')
        labels[h]=site,truth
    with (FOLDER/f'seed-{s}.lease').open('a') as f,patch.object(t.net,'unpack',t.unpack),patch.object(t.net.RawRows,'bind',t.bind):
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for a,w in cfg['families'].items():
            m,fingerprint,p,mult=z.load(a,s,True,w)
            tag=f"{a}-s{s}"
            match=expiry['fit_choices'][a]['weights'][str(s)]['sha']==fingerprint and expiry['fit_choices'][a]['alpha_multiplier']==mult
            cohort[a]={}
            for h in HSET:
                if match:
                    raw=OUT/f'held/tuned-{tag}-H{h}.npz'
                    cert=read(raw.with_suffix('.json'))
                    check(sha(raw)==cert['raw_sha'] and cert['weights_sha']==fingerprint,'cannot reuse nonmatching primary raw')
                    with np.load(raw,allow_pickle=False) as t0:
                        check(np.array_equal(t0['ids'],d[h]['ids']) and np.array_equal(t0['caps'],MAIN),'main raw case mismatch')
                        bits=t0['bits'][:,:,[MAIN.index(k) for k in CAP]]
                    meter=None
                else:
                    raw=FOLDER/f'{tag}-H{h}.npz'
                    certf=raw.with_suffix('.json')
                    if certf.exists():
                        old=read(certf);check(old['raw_sha']==sha(raw) and old['seal']==sha(LOCK),'partial extra raw corrupt')
                        with np.load(raw,allow_pickle=False) as z0:
                            check(np.array_equal(z0['ids'],d[h]['ids']) and np.array_equal(z0['caps'],CAP),'partial ID mismatch')
                            bits=z0['bits']
                        meter=old['clock']
                    else:
                        check(not raw.exists(),'incomplete prior case; do not overwrite unnoticed')
                        features={key:d[h][key] for key in ('A','b','known')}
                        bits,meter=t.trace(m,a,features,s,h,p,mult,CAP)
                        savez(raw,bits=bits,ids=d[h]['ids'],caps=np.asarray(CAP))
                        put(certf,dict(raw_sha=sha(raw),seal=sha(LOCK),clock=meter,weights_sha=fingerprint))
                site,truth=labels[h]
                metrics=cold.cell(d[h],site,truth,dict(bits=bits,caps=np.asarray(CAP),ids=d[h]['ids']),CAP,tag+f'-H{h}')
                result=cold.counts(metrics,CAP)
                cohort[a][str(h)]=dict(counts=result,raw_sha=sha(raw),source=str(raw.relative_to(OUT)),physical_duplicate_avoided=match,clock=meter)
        end=FOLDER/f'cold-s{s}.json'
        receipt=dict(seal=sha(LOCK),choice_sha=sha(OUT/'selection.json'),per_family=cohort)
        if end.exists():check(read(end)==receipt,'equal exposure receipt changed')
        else:put(end,receipt)
        print('equal new exposure cold',s,sha(end),flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=('lock','grade'))
    a.add_argument('--seed',type=int,choices=z.SEEDS)
    v=a.parse_args()
    if v.stage=='lock': selection()
    else:grade(v.seed)
if __name__=='__main__':main()
