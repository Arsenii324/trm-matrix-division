import json,os,sys,time,stat,hashlib
from pathlib import Path
D=Path(sys.argv[1]);W=Path("/workspace/scratch/9f4aa31a2d70")
A=W/"sapfir-colab-verification-20261218/strm-author-clean16/exposure-H16/admission.py"
H=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
def f(path):
    v=os.statvfs(path);return v.f_frsize*v.f_bavail
def s():return list(map(int,Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
assert D.parent==Path("/dev/shm") and stat.S_IMODE(D.stat().st_mode)==0o700 and D.stat().st_dev not in [W.stat().st_dev,Path("/tmp").stat().st_dev]
cnt=len(os.sched_getaffinity(0));a=s();idle=[];steal=[]
for i in range(3):
    time.sleep(.85);b=s();dd=max(1,sum(b)-sum(a));idle+=[cnt*(b[3]-a[3])/dd];steal+=[(b[7]-a[7])/dd];a=b
mem=int(next(l.split()[1]for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))*1024
wf=3715641344;tf=4331667456
OK=min(idle)>=2.25 and max(steal)<.08 and mem>=4*(1<<30) and f(W)>=wf and f("/tmp")>=tf and f(D)>=64*(1<<20)
assert H(A)=="4b08c82af15166cd9083d986b981a4a448f6558a7eb7976389b5ba8e7138395a"
p=dict(scope="only one nice19 H12 source GraphSTRM state fork/readout diagnostic",physical_gauge=idle,steal=steal,mem=mem,
       W_floor=wf,W_now=f(W),tmp_floor=tf,tmp_now=f("/tmp"),RAM_available=f(D),nice=19,threads=1,admit=bool(OK),
       maximum_block_calls=3584,guard_sha=H(A),sim_source_sha=H(D/"fork.py"),prelock_sha=H(D/"PRELOCK.md"),utc_epoch=time.time())
with (D/"ADMISSION.json").open("x")as x:json.dump(p,x,indent=2,sort_keys=True);x.write("\n")
print("E11_FORK_PHYSICAL_ADMISSION",json.dumps(p,sort_keys=True),flush=True)
sys.exit(0 if OK else 7)
