"""Regrade archived fixed synthetic TRAIN/DEV V3 words; no model, GPU or provider."""
from collections import defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

P=Path(__file__).resolve().parent
MS=(36,42,48)
VIEWS=(0,8,16)
SEEDS=(11,29)
ACTORS=("strm","attention","pairs")
CAPS={"train":(8,16,32,64),"dev":(8,16,32,64,96,128)}

def need(ok,message):
 if not ok: raise ValueError(message)

def sha(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()

def rows(name):
 with (P/"results"/name).open(newline="") as f:
  for row in csv.DictReader(f):
   yield {k:(int(v) if k not in ("role","actor","raw_sha") else v) for k,v in row.items()}

def main():
 manifest=json.loads((P/"SHA256-MANIFEST.json").read_bytes())
 for k,r in manifest.items():
  p=P/k
  need(p.resolve().is_relative_to(P) and p.is_file() and not p.is_symlink() and
       p.stat().st_size==r["bytes"] and sha(p)==r["sha256"],f"published member bytes changed: {k}")
 cells={}
 for r in rows("per_m.csv"):
  key=tuple(r[k] for k in ("role","actor","seed","m","pins","K"))
  need(key not in cells,"duplicates in per-cell table")
  cells[key]=r
 stats=defaultdict(lambda:dict(n=0,full=0,n_clauses=0,clauses=0,n_free=0,free=0))
 nwords=0
 for role,cap in CAPS.items():
  for m in MS:
   with np.load(P/"panels"/f"{role}-m{m}.npz",allow_pickle=False) as t:
    need(set(t.files)=={"A","b","known_views","y","index"},"unexpected panel fields")
    A,b,known,y,idx=(t[k] for k in ("A","b","known_views","y","index"))
   need(A.shape==(96,m,81) and b.shape==(96,m) and known.shape==(96,3,81) and y.shape==(96,81)
        and len(set(idx.tolist()))==96 and (np.sum(A,axis=2)==3).all() and (np.sum(A.any(axis=1),axis=1)==24).all(),
        "not the declared finite shape")
   need(np.array_equal((known<0).sum(axis=2),np.broadcast_to([24,16,8],(96,3))) and
        ((known<0)|(known==y[:,None,:])).all(),"invalid target/visible bits")
   coord=np.where(A)[2].reshape(96,m,3)
   truth=np.bitwise_xor.reduce(y[np.arange(96)[:,None,None],coord],axis=-1)
   need(np.array_equal(truth,b),"claimed reference is not valid")
   broken=y[0].copy()
   broken[np.flatnonzero(A[0].any(0))[0]]^=1
   need(not np.array_equal(np.bitwise_xor.reduce(broken[coord[0]],axis=-1),b[0]),"implemented grade failed one-bit negative fixture")
   for seed,actor,view in itertools.product(SEEDS,ACTORS,VIEWS):
    raw=P/"raw"/f"{role}-{actor}-s{seed}-m{m}-pins{view}.npz"
    hh=sha(raw)
    with np.load(raw,allow_pickle=False) as x:
     need(set(x.files)=={"bits","ids","caps","ambient"} and np.array_equal(x["caps"],cap) and
          np.array_equal(x["ids"],idx) and int(x["ambient"])==81,"recorded clock or row identity mismatched")
     packed=x["bits"]
     need(packed.shape==(96,len(cap),11) and packed.dtype==np.uint8,"invalid raw packed input")
    captures=np.unpackbits(packed,axis=-1,bitorder="little")
    need(not captures[:,:,81:].any(),"nonzero packing tail")
    words=captures[:,:,:81]
    p=known[:,VIEWS.index(view)]
    need(((p[:,None,:]<0)|(words==p[:,None,:])).all(),"actual observed bits were changed")
    matching=(words==y[:,None,:])
    sat = np.bitwise_xor.reduce(words[np.arange(96)[:,None,None,None],np.arange(len(cap))[None,:,None,None],
                                        coord[:,None,:,:]],axis=-1)==b[:,None,:]
    need(np.array_equal(sat.all(2),matching.all(2)),"constraint and uniquely admitted output validity differ")
    for j,k in enumerate(cap):
     key=(role,actor,seed,m,view,k)
     want=dict(n=96,full=int(sat[:,j].all(1).sum()),n_clauses=96*m,clauses=int(sat[:,j].sum()),
               n_free=96*(24-view),free=int((matching[:,j]&(p<0)).sum()))
     row=cells.pop(key)
     need(row["raw_sha"]==hh and all(row[x]==v for x,v in want.items()),f"independent observed grade differs: {key}")
     for x,v in want.items():
      stats[(role,actor,seed,view,k)][x]+=v
     nwords+=96
 need(not cells and nwords==51840,"extra registered per-cell rows or words missing")
 for row in rows("pooled.csv"):
  key=tuple(row[x] for x in ("role","actor","seed","pins","K"))
  need(all(row[x]==v for x,v in stats.pop(key).items()),f"pooled exact metric differs: {key}")
 need(not stats,"missing some pooled cells")
 print("51,840 physical saved words; all 540 split × method × seed × density × pins × cap rows and 180 pooled rows verified.")
if __name__=="__main__":main()
