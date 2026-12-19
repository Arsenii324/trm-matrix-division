"""Descriptive leave-one-training-length-out check on the sealed L19 count table.

No fitting of models or curve parameters. The other TWO training-length curves
contribute equally, after interpolation in log H or log(H/T). Both comparisons
use the exact same measured target H points and only common source support.
"""

import argparse
from bisect import bisect_left
import csv
from fractions import Fraction
import hashlib
import io
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import mean


HOME = Path(__file__).resolve().parents[2] / 'artifacts/L19'
TRAIN = (6,12,24)
TEST = (6,12,18,24,30,36,42,48,54,60,64,66,72)
MODELS = ('strm','attention','pairs')
SEEDS = (11,29,53)
METRICS = ('full','far')
BASE = (8,16,24,32,48,64,96,128,160)


def req(ok, note):
    if not ok:
        raise ValueError(note)


def log_interp(x,joint):
    xx,yy = zip(*joint)
    req(xx[0] <= x <= xx[-1], 'no extrapolation')
    j=bisect_left(xx,x)
    if xx[j] == x:
        return yy[j]
    lo,hi=math.log(xx[j-1]),math.log(xx[j]); q=(math.log(x)-lo)/(hi-lo)
    return yy[j-1] + q*(yy[j]-yy[j-1])


def diagnose(curve):
    summaries={}
    for mode,measure,m in product(('K128','K2H'),METRICS,MODELS):
        folds={}
        for held in TRAIN:
            other=[t for t in TRAIN if t!=held]
            actual={h:curve[m,held,h,mode,measure] for h in TEST}
            absolute=[[(Fraction(h),curve[m,t,h,mode,measure]) for h in TEST] for t in other]
            ratio=[[(Fraction(h,t),curve[m,t,h,mode,measure]) for h in TEST] for t in other]
            common=[h for h in TEST if all(x[0][0] <= Fraction(h,held) <= x[-1][0] for x in ratio) and
                    all(x[0][0] <= Fraction(h) <= x[-1][0] for x in absolute)]
            req(bool(common),'fold has no common interpolatable measured points')
            rows={}
            for h in common:
                pa=mean(log_interp(Fraction(h),p) for p in absolute)
                pr=mean(log_interp(Fraction(h,held),p) for p in ratio)
                rows[str(h)]=dict(measured_pp=actual[h],abs_prediction_pp=pa,ratio_prediction_pp=pr,
                    squared_error_abs=(pa-actual[h])**2,squared_error_ratio=(pr-actual[h])**2)
            folds[str(held)]=dict(other_train_lengths=other,eligible_H=common,target_points=len(common),
                obs_10_to_90_pp=sum(10<=actual[h]<=90 for h in common),points=rows,
                rmse_abs_pp=math.sqrt(mean(x['squared_error_abs'] for x in rows.values())),
                rmse_ratio_pp=math.sqrt(mean(x['squared_error_ratio'] for x in rows.values())))
        ar=mean(x['rmse_abs_pp'] for x in folds.values());rr=mean(x['rmse_ratio_pp'] for x in folds.values())
        summaries[f'{m}-{measure}-{mode}']=dict(abs_equal_fold_rmse_pp=ar,ratio_equal_fold_rmse_pp=rr,
            ratio_minus_abs_pp=rr-ar,folds=folds)
    return summaries


def main_rows(raw):
    keys={}; cols={'panel','model','train_h','test_h','seed','K','pairs','full','far'}
    r=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    req(cols <= set(r.fieldnames or ()), 'wrong primary cold-count schema')
    for line in r:
        if line['panel'] != 'main':
            continue
        m=line['model'];t,h,s,k,q,w,f=(int(line[v]) for v in ('train_h','test_h','seed','K','pairs','full','far'))
        req(m in MODELS and t in TRAIN and h in TEST and s in SEEDS and k in (*BASE,2*h) and
            q == 48 and 0 <= w <= f <= q,'coordinate or paired full/far counts invalid')
        key=(m,t,h,s,k)
        req(key not in keys,'duplicate primary actor/cap row')
        keys[key]=(w,f)
    expected={(m,t,h,s,k) for m,t,h,s in product(MODELS,TRAIN,TEST,SEEDS) for k in set((*BASE,2*h))}
    req(expected == set(keys),'not the complete 27 × 13 measured-grid CSV')
    curves={}
    for m,t,h in product(MODELS,TRAIN,TEST):
        for label,k in (('K128',128),('K2H',2*h)):
            for j,metric in enumerate(METRICS):
                curves[m,t,h,label,metric]=100*sum(keys[m,t,h,s,k][j] for s in SEEDS)/(48*len(SEEDS))
    return curves


def test():
    eligibility={6:[6,12,18],12:[12,18,24,30,36],24:[24,30,36,42,48,54,60,64,66,72]}
    for use_ratio in (False,True):
        c={(m,t,h,k,q):30+7*math.log(h/t if use_ratio else h)
            for m,t,h,k,q in product(MODELS,TRAIN,TEST,('K128','K2H'),METRICS)}
        d=diagnose(c)
        for row in d.values():
            for t,hs in eligibility.items():
                req(row['folds'][str(t)]['eligible_H']==hs,'changed identical target support')
            win='ratio' if use_ratio else 'abs'; lose='abs' if use_ratio else 'ratio'
            req(abs(row[f'{win}_equal_fold_rmse_pp'])<1e-10 and row[f'{lose}_equal_fold_rmse_pp']>1,
                'oracle scaling fixture is not distinguished')
    print('Synthetic LOOT passes: exact absolute/ratio signals, identical in-support folds and log interpolation.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test',action='store_true')
    group.add_argument('--csv-sha')
    p.add_argument('--csv',type=Path,default=HOME/'cold-held-main-counts.csv')
    p.add_argument('--output',type=Path,default=HOME/'cold-held-loot.json')
    c=p.parse_args()
    if c.self_test:
        test()
        return
    raw=c.csv.read_bytes();sha=hashlib.sha256(raw).hexdigest()
    req(sha==c.csv_sha,'not the independently sealed count bytes')
    out=dict(csv_sha=sha,source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Descriptive; predicts only held train-length folds from the other two curves on the same supported measured test Hs. No fitted parametric law or external extrapolation.',
        target='seed-pooled percentage, equal case count and equal weight of the three folds',
        predictions='arithmetic mean of the other TWO linear interpolations in log H or log(H/Htrain), exact common range',
        results=diagnose(main_rows(raw)))
    body=json.dumps(out,sort_keys=True,allow_nan=False,indent=2)+'\n'
    if c.output.exists():
        req(c.output.read_text()==body,'refusing to alter existing result')
    else:
        tmp=c.output.with_suffix(f'.{os.getpid()}.part')
        with tmp.open('x') as x:
            x.write(body);x.flush();os.fsync(x.fileno())
        try:
            os.link(tmp,c.output)
        finally:
            tmp.unlink()
    print(c.output,hashlib.sha256(body.encode()).hexdigest())


if __name__ == '__main__':
    main()
