"""Regrade the archived, fixed, finite RESET/PARITY F34 evidence without models."""
import csv,hashlib,itertools,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
TAPS=(4,8,16,32,64)
KEYS=tuple(itertools.product((29,53),("stock-dense","conditional-snapshot-token-rms")))

def req(ok, reason):
 if not ok: raise ValueError(reason)

def run():
 given=json.loads((P/"SHA256-MANIFEST.json").read_bytes())
 for k,r in given.items():
  b=(P/k).read_bytes()
  req((P/k).resolve().is_relative_to(P) and len(b)==r["bytes"] and hashlib.sha256(b).hexdigest()==r["sha256"],
      "manifest member mismatch "+k)
 with np.load(P/"inputs.npz",allow_pickle=False) as x:
  ids,labels,cells=x["index"],x["y"],x["cells"]
 req(ids.shape==(192,) and len(set(ids))==192 and labels.shape==(192,4,2,65) and cells.shape==(192,5),"wrong finite cohort")
 with (P/"counts.csv").open(newline="") as f:
  a={tuple(int(x[k]) if k in ("seed","K","position") else x[k] for k in ("seed","actor","K","kind","position")):
     {k:int(x[k]) for k in ("whole_fixed_last","whole_native_min","whole_covered_at_saved_visits","n")}
     for x in csv.DictReader(f)}
 req(len(a)==64,"not the exact selected grid")
 for seed,actor in KEYS:
  with np.load(P/"raw"/f"{seed}-{actor}.npz",allow_pickle=False) as x:
   req(set(x.files)=={"index","board","energy","original_first32_board","original_first32_energy"} and np.array_equal(x["index"],ids),
       "wrong exact raw actor or case indices")
   board=x["board"]; energy=x["energy"]
   req(board.shape==(5,192,4,2,65) and energy.shape==(5,192,4,2) and
       board.dtype==np.uint8 and np.isfinite(energy).all(),"wrong stored tuples or dtype")
   req(np.array_equal(board[:4],x["original_first32_board"]) and np.array_equal(energy[:4],x["original_first32_energy"]),
       "nested 64 trajectory no longer reproduces actual original first 32 saved words and scores")
  for K,visits in ((32,4),(64,5)):
   for kind,name in ((0,"RESET"),(1,"PARITY")):
    for position in (35,43,51,59):
     mask=(cells[:,0]==kind)&(cells[:,1]==position)
     req(int(mask.sum())==24,"wrong geometry count/cluster")
     b=board[:visits,mask,:3,:,1:position+1]
     y=labels[mask,:3,:,1:position+1]
     en=energy[:visits,mask,:3,:]
     req(np.isin(y,(1,2)).all(),"a masked or invalid label was scored")
     exact=(b==y[None]).all(-1)
     pick=en.argmin(axis=0)
     got=(int(exact[-1].sum()),int(np.take_along_axis(exact,pick[None],axis=0).sum()),
          int(exact.any(0).sum()),144)
     want=tuple(a.pop((seed,actor,K,name,position)).values())
     req(got==want, f"exact original count mismatch {seed} {actor} {K} {name} {position}")
 req(not a,"unexpected extra receipts")
 print("F34: four trajectories x 192 paired geometries, four saved prefix depths replay exactly; all 64 whole/selection/coverage count rows match.")
if __name__=="__main__":run()
