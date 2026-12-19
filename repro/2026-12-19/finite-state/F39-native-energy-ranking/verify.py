#!/usr/bin/env python3
"""Verify the frozen public evidence, optionally reanalyze without a model."""
import argparse
import importlib.util
import json
from hashlib import sha256
from pathlib import Path
import math
import sys
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'F38-evidence'
def H(path):return sha256(path.read_bytes()).hexdigest()
def R(path):return json.loads(path.read_bytes())
def need(a,b):
    if not a:raise ValueError(b)
def equal(x,y):
    if isinstance(x,dict):return isinstance(y,dict) and set(x)==set(y) and all(equal(x[k],y[k]) for k in x)
    if isinstance(x,list):return isinstance(y,list) and len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y,strict=True))
    if isinstance(x,float):return isinstance(y,(int,float)) and math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12)
    return x==y
def main():
    q=argparse.ArgumentParser()
    q.add_argument('--reanalyze',action='store_true')
    a=q.parse_args()
    lock=R(HERE/'MANIFEST.json')
    for k,v in lock['published_files'].items():
        need(H(HERE/k)==v,k)
    for k,v in lock['shared_f38_inputs'].items():
        need(H(OLD/k)==v,k)
    got=R(HERE/'RESULT.json')
    need(got['analyzer_sha']==H(HERE/'original_analysis.py') and got['locked_diagnostic']==H(HERE/'PRELOCK.md'),'source custody')
    need(set(got['all'])=={'29','53'} and len(lock['shared_f38_inputs'])==14,'reused artifact roster')
    want={(29,'RESET'):(763,758,112),(29,'PARITY'):(708,697,3),(53,'RESET'):(768,768,768),(53,'PARITY'):(768,768,768)}
    for (s,m),vals in want.items():
        cell=got['all'][str(s)]['long_endpoint_K8'][f'late:32:{m}:43']
        need(tuple(cell[x] for x in ('coverage','last','native'))==vals and cell['all_input_start_variant']==768,'published exact count')
    if a.reanalyze:
        import numpy as np
        spec=importlib.util.spec_from_file_location('f39_original',HERE/'original_analysis.py')
        old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
        root=OLD/'held'/'observations'
        proof=R(root/'independent-cold-proof.json')
        with np.load(OLD/'held'/'inputs.npz',allow_pickle=False) as t:
            y,cells=(t[k] for k in ('y','cells'))
        total=0
        for s in old.SEEDS:
            for arm in old.ARMS:
                k=f'{s}-{arm}'
                p=root/(k+'.npz')
                need(R(root/(k+'.json'))['raw']==H(p),'physical observations')
                with np.load(p,allow_pickle=False) as t:
                    e=np.stack([t[f'energy_{i}'] for i in old.CAPS]); w=np.stack([t[f'boards_{i}'] for i in old.CAPS])
                for j,phase,qs in [(1,'early',(19,31)),(2,'late',(43,59))]:
                    for taskid,task in enumerate(('RESET','PARITY')):
                        for h in qs:
                            ids=np.where((cells[:,0]==taskid)&(cells[:,j]==h))[0]
                            need(len(ids)==96,'unexpected paired cell')
                            for cap in (32,64):
                                n=old.CAPS.index(cap)+1
                                tag=f'{phase}:{cap}:{task}:{h}'
                                x=old.metric(e[:n,ids],w[:n,ids,:,:,1:h+1],y[ids,:,:,1:h+1],ids)
                                c=proof['held_frequency'][str(s)][arm]['summary'][tag]['all_counts']
                                need((x['last'],x['native'],x['coverage'])==(c['full'],c['minE_full'],c['oracle_full']),'prior cold anchor')
                                need(equal(x,got['all'][str(s)][arm][tag]),f'archived result differs: {k}/{tag}')
                                total+=1
        print(f'{total} scientific cells exactly regraded (float rounding tolerance 1e-12)')
    print('14 shared inputs, exact original source, and all four headline count triples verified')
if __name__=='__main__':main()
