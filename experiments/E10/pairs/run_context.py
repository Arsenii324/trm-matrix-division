"""One serial auxiliary worker. Reuse E10 stage code, changing only output names and the documented ceiling rule."""
import context
from context import ROOT,HERE,OPTIONS,read,sha,put
import importlib.util
spec=importlib.util.spec_from_file_location("e10_schedule",HERE.parent/"run.py")
run=importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
import sys
import os
import subprocess
import time

run.OUT=ROOT

def train(key,end,seed=11):
    stage=run.stage(key,seed,end)
    if not stage.exists():
        with (ROOT/f'{key}-s{seed}.log').open('a') as log:
            subprocess.run([sys.executable,'-u',str(HERE/'context.py'),key,str(seed),str(end)],
                env=os.environ|{k:'1' for k in ('PYTHONDONTWRITEBYTECODE','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
                check=True,stdout=log,stderr=log)
    r=read(stage)
    assert r['checkpoint_sha']==sha(stage.with_name(f'{end}.pt'))
    assert r['prediction_sha']==sha(stage.with_name(f'dev-{end}.npz'))
    print(time.asctime(),key,seed,end,run.total(key,seed,end),flush=True)


def main():
    for k in OPTIONS:
        train(k,800)
    top=sorted(OPTIONS,key=lambda k:run.total(k,11,800),reverse=True)[:3]
    run.lock('finalists',dict(arms=top,driver=sha(HERE/'run_context.py')))
    for k in top:
        train(k,3200)
    k=max(top,key=lambda t:run.total(t,11,3200))
    stages=[200,800,1600,3200]
    if run.total(k,11,3200)[0] < .99*1536:
        train(k,6400)
        stages.append(6400)
        a,b=[read(run.stage(k,11,n))['counts'] for n in (3200,6400)]
        if (any(b[d]['whole']<.99*512 and b[d]['whole']-a[d]['whole']>=.01*512 for d in a)
            or run.total(k,11,6400)[0]-run.total(k,11,3200)[0]>=.01*1536):
            train(k,12800)
            stages.append(12800)
    chosen=max(stages,key=lambda n:run.total(k,11,n))
    run.lock('selection',dict(arm=k,steps=chosen,cap=8,source=sha(HERE/'context.py'),driver=sha(HERE/'run_context.py'),
                              dev=sha(run.stage(k,11,chosen))))
    for seed in (29,53):
        train(k,chosen,seed)
    run.lock('complete',{str(s):sha(run.stage(k,s,chosen)) for s in (11,29,53)})

if __name__=='__main__':
    main()
