#!/usr/bin/env python3
from pathlib import Path
from hashlib import sha256
import csv
import json
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
OLD=HERE.with_name('e11-steps')/'evidence'
sys.path.insert(0,str(OLD))
from verify import RECEIPT, banks, checked, output_grade, require
R=json.loads((HERE/'receipt.json').read_bytes())
MODELS=('strm','pairs','attention')
S=(11,29,53)
def digest(f): return sha256(f.read_bytes()).hexdigest()
def main():
    require(all(digest(OLD/k)==v for k,v in R['portable_historical_modules_sha256'].items()),'native source pin')
    require(digest(HERE/'decisions-by-update.csv')==R['exact_csv_sha256'],'released CSV hash')
    table={}
    with (HERE/'decisions-by-update.csv').open() as f:
        for r in csv.DictReader(f):
            key=(int(r['H']),r['model'],int(r['seed_0_is_pooled']),int(r['K']))
            require(key not in table,'duplicated CSV index')
            table[key]=tuple(int(r[x]) for x in ('paired_geometries_times_seeds','whole_both','far_both'))
    vows={(i['H'],i['model'],i['seed']):i for i in R['actor_cells']}
    total=0
    for H in (12,24):
        D=banks(H)
        with np.load(HERE/f'H{H}-sign-words.npz',allow_pickle=False) as actual, np.load(OLD/RECEIPT['signed_return_files'][str(H)]['path'],allow_pickle=False) as old:
            require(set(actual)=={f'{m}-{s}' for m in MODELS for s in S},'actor scope')
            require(digest(OLD/RECEIPT['signed_return_files'][str(H)]['path'])==RECEIPT['signed_return_files'][str(H)]['sha256'],'Mac custody')
            for m in MODELS:
                pooled=np.zeros((2,512),dtype=np.int64)
                for s in S:
                    a=vows.pop((H,m,s))
                    p=actual[f'{m}-{s}']
                    require(list(p.shape)==a['byte_shape'] and sha256(p.tobytes()).hexdigest()==a['raw_packed_sha256'],'original packed words changed')
                    v=np.unpackbits(p,count=2*H+1,axis=-1,bitorder='little')
                    whole,profile,_=output_grade(D,H,v)
                    raw=np.stack([whole.sum(0),profile[:,:,-1].sum(0)])
                    pooled+=raw
                    counts=a['platform_crosscheck']
                    archived=np.unpackbits(old[f'{m}-{s}'],count=2*H+1,axis=-1,bitorder='little')
                    aw,ap,_=output_grade(D,H,archived)
                    delta=(archived!=v[:,:,:128]) & (D['known'][:,None,None,:]<0)
                    require(int(delta.sum())==counts['unobserved_disagreements'],'historical free sign receipt changed')
                    require([int(aw[:,-1].sum()),int(ap[:,-1,-1].sum())]==counts['old_K128'],'historical grade changed')
                    require(a['full_physical_updates']==512 and len(a['views'])==2 and all(x['actual_module_calls']==1024 for x in a['views'])
                            and all(x['raw_prefix_same_backend_exact'] and x['physical_module_calls']==256 for x in a['separate_K128']),'clock not physical')
                    require(a['checkpoint_sha256']==RECEIPT['fits'][f'{m}-{s}']['sha256'],'weight checkpoint mismatch')
                    for k,nums in enumerate(raw.T,1):
                        require(table.pop((H,m,s,k),None)==(64,*map(int,nums)),'row disagrees with signed witness')
                    total+=v.shape[0]*v.shape[1]*v.shape[2]
                for k,nums in enumerate(pooled.T,1):
                    require(table.pop((H,m,0,k),None)==(192,*map(int,nums)),'pooled result disagrees')
    require(not table and not vows and total==R['independently_graded_words'],'uncovered rows')
    print(f'{total:,} witness words, 12,288 exact metric rows, 18 actor receipts')
if __name__=='__main__':main()
