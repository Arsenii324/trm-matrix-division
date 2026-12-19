"""Finite development-only schedule. Fitted stages are safe to resume."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import os
import time
from arms import ARMS,OUT,HERE,read,sha,put

def stage(arm,seed,end):
    return OUT/arm/f'ebr-masked-s{seed}'/f'dev-{end}.json'


def execute(task):
    arm,seed,end=task
    record=stage(*task)
    if record.exists():
        r=read(record)
        assert r['checkpoint_sha']==sha(record.with_name(f'{end}.pt'))
        return
    env=os.environ|{k:'1' for k in ('PYTHONDONTWRITEBYTECODE','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}
    with (OUT/f'{arm}-{seed}.log').open('a') as log:
        v=subprocess.run([sys.executable,'-u',str(HERE/'arms.py'),arm,str(seed),str(end)],
                         env=env,stdout=log,stderr=log)
    assert v.returncode==0,task
    print(time.asctime(),task,total(*task),flush=True)


def total(arm,seed,end):
    x=read(stage(arm,seed,end))['counts']
    return tuple(sum(d[k] for d in x.values()) for k in ('whole','correct_rows'))


def lock(name,data):
    f=OUT/f'{name}.json'
    if f.exists():
        assert read(f)==data
    else:
        put(f,data)


def run():
    with ThreadPoolExecutor(3) as pool:
        def jobs(arms,end,seeds=(11,)):
            list(pool.map(execute,[(k,s,end) for k in arms for s in seeds]))
        jobs(ARMS,800)
        finalists=sorted(ARMS,key=lambda k:total(k,11,800),reverse=True)[:3]
        lock('finalists',dict(arms=finalists,run_sha=sha(HERE/'run.py')))
        jobs(finalists,3200)
        best=max(finalists,key=lambda k:total(k,11,3200))
        jobs([best],6400)
        a,b=[read(stage(best,11,n))['counts'] for n in (3200,6400)]
        extend=any(b[d]['whole']<.99*512 and b[d]['whole']-a[d]['whole']>=.01*512 for d in a)
        extend=extend or total(best,11,6400)[0]-total(best,11,3200)[0]>=.01*1536
        if extend:
            jobs([best],12800)
        steps=[200,800,1600,3200,6400]+([12800] if extend else [])
        picked=max(steps,key=lambda n:total(best,11,n))
        assert total(best,11,picked)[0]>60,'diagnose floor'
        lock('selection',dict(arm=best,steps=picked,extended=extend,cap=8,source=sha(HERE/'arms.py'),
                              dev=sha(stage(best,11,picked)),driver=sha(HERE/'run.py')))
        jobs([best],picked,(29,53))
        lock('complete',{str(s):sha(stage(best,s,picked)) for s in (11,29,53)})
        print('Verified stages, no final data accessed',flush=True)

if __name__=='__main__':
    run()
