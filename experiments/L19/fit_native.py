"""One physical scoped Mac supervisor, five/six nice single-CPU workers; no held data."""
import fcntl,concurrent.futures as cf,os,re,subprocess,sys,time,shutil
from pathlib import Path
import l19_data as d
from bench_bank import check,read,sha,put
OUT=d.OUT;HERE=d.HERE
PHYS=OUT/'native-fits';PHYS.mkdir(exist_ok=True)
P=sys.executable
def host(before=False):
    check(sys.platform=='darwin' and not (OUT/'PAUSE').exists(),'Mac-only or requested pause')
    tx=subprocess.check_output(['/usr/bin/top','-l','4','-s','1','-n','0'],text=True,timeout=10)
    idle=[float(i)for i in re.findall(r'([\d.]+)% idle',tx)[1:]]
    mem=int(re.search(r'System-wide memory free percentage:\s*(\d+)',subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True))[1])
    temp=subprocess.check_output(['/usr/bin/pmset','-g','therm'],text=True)
    free=shutil.disk_usage(OUT).free
    min_idle=60 if before else 12
    check(len(idle)==3 and min(idle)>=min_idle and mem>=46 and 'CPU_Speed_Limit' not in temp and free>6*(1<<30),(idle,mem,temp,free))
    return {'idle':idle,'memory_pressure_free_pct':mem,'thermal':temp.strip(),'free_bytes':free}
def tasks():
    th=(24,12,6);seed=(11,29,53)
    return [[('attention',h,s)for h in th]for s in seed]+[
      [('strm',h,s)for s in seed[:2]for h in th],
      [('strm',h,53)for h in th]+[('pairs',h,53)for h in th],
      [('pairs',h,s)for s in seed[:2]for h in th]]
def lane(job,trim):
    env=os.environ|{k:'1'for k in ('PYTHONDONTWRITEBYTECODE','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')}
    # Recheck shared resources before additional roles, not an idle burn while a role is working.
    mode,chain=job; rows=[]
    for a,h,s in chain:
        check(not (OUT/'PAUSE').is_file(),'explicit pause; no new model')
        leaf=PHYS/f'{a}-T{h}-s{s}.log'
        f=OUT/f'fits/{a}-T{h}-s{s}/complete.json'
        if not f.exists():
            with leaf.open('a')as w:
                proc=subprocess.Popen(['/usr/bin/nice','-n','12',P,'-u',str(HERE/'l19_fit.py'),'--actor',a,'--train-h',str(h),'--seed',str(s)],
                                      stdout=w,stderr=w,env=env)
                print('live physical fit',a,h,s,proc.pid,flush=True)
                check(proc.wait()==0,f'{a,h,s} failed, see its own log; no duplicate')
        check(f.is_file(),'fit process exit without exact terminal leaf')
        x=read(f);check(x['manifest']['family']==a and x['manifest']['ambient']==d.N,'wrong terminal scope')
        print('finished',a,h,s,round(x['history'][-1]['cpu_s'],3),sha(f),flush=True)
        rows.append((a,h,s,sha(f)))
    return rows
def main():
    before=host(True);jobs=tasks()
    if min(before['idle'])<71:
        tail=jobs.pop()
        jobs[-1].extend(tail)
    assert len({tuple(r)for lane0 in jobs for r in lane0})==sum(map(len,jobs))==27
    with (PHYS/'supervision.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done=PHYS/'complete.json';check(not done.exists(),'native fits already completed')
        a=PHYS/'admission.json'
        if not a.is_file():put(a,dict(pid=os.getpid(),epoch=time.time(),phys=before,lanes=len(jobs),jobs=jobs))
        print('admitted',len(jobs),before,flush=True)
        with cf.ThreadPoolExecutor(len(jobs))as pool:
            result=list(pool.map(lambda item:lane(item,False),enumerate(jobs)))
        rows=[t for lane0 in result for t in lane0];check(len(rows)==27 and len(set(tuple(r[:3])for r in rows))==27,'queue duplicate/missing')
        put(done,dict(fits=rows,recorded_optimizer_tasks=27,wall_start=read(a)['epoch'],wall_finish=time.time(),
                   first_admission=sha(a),protocol=sha(HERE/'plan.md')))
        print('L19 physical fits closed',sha(done),flush=True)
if __name__=='__main__':main()
