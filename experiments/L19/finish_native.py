"""One exact speed-critical supervisor: overlap qualified DEV with fits, then checkpoint-sealed held."""
from concurrent.futures import FIRST_COMPLETED,ThreadPoolExecutor,wait
from pathlib import Path
import fcntl,itertools,os,re,sys,time,subprocess
from statistics import median
import l19_data as d
from bench_bank import check,read,sha,put
HERE=d.HERE;OUT=d.OUT;P=sys.executable
MODELS=('strm','attention','pairs');SEEDS=(11,29,53); DV=SEEDS[:2]
def all_jobs():
    return list(itertools.product(('attention','strm','pairs'),(24,12,6),SEEDS))
def ID(x):
    a,T,s=x
    return f'{a}-T{T}-s{s}'
def clock_need():
    return all((OUT/f'fits/{tag}-T12-s29/complete.json').exists()for tag in MODELS)
def ready(j):
    return (OUT/f'fits/{ID(j)}/complete.json').is_file()
def features(opt,j=None):
    cmd=['/usr/bin/nice','-n','12',P,'-u',str(HERE/'l19_eval.py'),opt]
    if j is not None:
        a,T,s=j;cmd+=['--actor',a,'--train-h',str(T),'--seed',str(s)]
    return cmd
def job(opt,j=None):
    leaf=OUT/'native-eval'/f"{opt}{'-'+ID(j)if j else ''}.log"
    check(not (OUT/'PAUSE').exists(),'explicit native pause')
    if opt=='clock' and (OUT/'timing-core.json').exists():return
    with leaf.open('a')as w:
        phys=subprocess.Popen(features(opt,j),stdout=w,stderr=w)
        print('native',opt,ID(j)if j else '',phys.pid,flush=True)
        check(phys.wait()==0,f'{opt} {j} failed; preserve exact partial; see {leaf}')
    print('closed',opt,ID(j)if j else '',flush=True)
def current_guard(phase):
    raw=subprocess.check_output(['/usr/bin/top','-l','4','-s','1','-n','0'],text=True,timeout=10)
    idle=[float(x)for x in re.findall(r'([\d.]+)% idle',raw)[1:]]
    mem=int(re.search(r'System-wide memory free percentage:\s*(\d+)',subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True))[1])
    thermal=subprocess.check_output(['/usr/bin/pmset','-g','therm'],text=True)
    check(len(idle)==3 and mem>=45 and 'CPU_Speed_Limit' not in thermal and not (OUT/'PAUSE').exists(),(phase,idle,mem,thermal))
    return dict(idle_pct=idle,memory_available_index_pct=mem,thermal=thermal,phase=phase)
def dev_run():
    todo={j for j in all_jobs()if j[2]in DV and not (OUT/f'dev-numeric/{ID(j)}/complete.json').is_file()}
    active=[]; kicked=(OUT/'timing-core.json').is_file(); start=time.monotonic()
    phys=current_guard('dev-stage with actual active fitting')
    workers=3 if min(phys['idle_pct'])>=40 else 2
    check(min(phys['idle_pct'])>=22,'Mac foreground busy; no added dev lanes')
    print('real dev overlap admission',workers,phys,flush=True)
    with ThreadPoolExecutor(workers)as pool:
        while todo or active or not kicked:
            for a0 in active.copy():
                if a0.done():a0.result();active.remove(a0)
            if not kicked and clock_need() and len(active)<workers:
                active.append(pool.submit(job,'clock'))
                kicked=True
            for j in [w for w in all_jobs()if w in todo and ready(w)][:max(0,workers-len(active))]:
                active.append(pool.submit(job,'dev',j));todo.remove(j)
            if todo or active or not kicked:
                check(time.monotonic()-start<13*60,'bounded supervisor kept scientific locks closed; check unfinished real fit')
                if active:wait(active,timeout=2,return_when=FIRST_COMPLETED)
                else:time.sleep(2)
    check((OUT/'timing-core.json').is_file(),'real timing did not seal')
def wait_all():
    start=time.monotonic()
    while not all(ready(j)for j in all_jobs()):
        check(time.monotonic()-start<10*60 and not (OUT/'PAUSE').exists(),'remaining native fit watchdog; no implicit relaunch')
        time.sleep(2)
def held_run():
    jobs=all_jobs()
    order=[j for j in jobs if j[0]=='attention']
    others=[j for j in jobs if j[0]!='attention']
    phys=current_guard('fresh held numerical after all selected weights and clocks')
    check(min(phys['idle_pct'])>=45,'Mac foreground busy; do not start held lanes')
    w=6 if min(phys['idle_pct'])>=70 and phys['memory_available_index_pct']>=54 else 5
    a=w-2
    def task(j):
        if not (OUT/'held'/f'done-{ID(j)}.json').is_file():job('raw-only',j)
    print('real held overlap admission',w,phys,flush=True)
    done0=[]
    with ThreadPoolExecutor(a)as aa,ThreadPoolExecutor(2)as bb:
        for j in order:done0.append(aa.submit(task,j))
        for j in others:done0.append(bb.submit(task,j))
        for t in done0:t.result()
    p=OUT/'native-eval'/'main-native-complete.json'
    put(p,dict(scope='27 actors × 13 held lengths, no grading in native source',selector=sha(OUT/'selection.json'),
               real_host=phys,launch_workers=w,stamps={ID(j):sha(OUT/'held'/f'done-{ID(j)}.json')for j in jobs}))
    print('L19 main native complete, independent grade eligible',sha(p),flush=True)
    # This is explicitly separate from the main output gate: send main plot work while the smaller companion is in flight.
    extra=current_guard('bounded matching/ambient width companions')
    check(min(extra['idle_pct'])>=37,'main raw already complete, defer companions under foreground load')
    with ThreadPoolExecutor(5 if min(extra['idle_pct'])>=61 else 4)as pool:
        done1=[pool.submit(job,'companion',j)for j in jobs]
        for t in done1:t.result()
    end=OUT/'native-eval'/'complete.json'
    put(end,dict(main_native=sha(p),companions={ID(j):sha(OUT/'companion'/ID(j)/'complete.json')for j in jobs}))
    print('L19 all scheduled native work physically complete',sha(end),flush=True)
def main():
    q=OUT/'native-eval';q.mkdir(exist_ok=True)
    with (q/'owner.lock').open('a')as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock=OUT/'selection.json'
        if not lock.exists():
            dev_run();wait_all();job('select')
        if not (OUT/'data/held-receipt.json').is_file():job('make-held')
        held_run()
if __name__=='__main__':main()
