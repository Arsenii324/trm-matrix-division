"""Recount an unchanged finite R21 recording without importing any trained model."""
import csv, hashlib, io, itertools, json, os
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parents[2] / "artifacts/R21-paired-pins"
AXES = itertools.product
SEEDS, TYPES, CAPS = (11,29,53), ("strm", "attention", "pairs"), (16,32,64,96,128)
VIEWS = ("no-active-pins", "random-eight", "same-degree-placebo", "more-local-starts")

def need(flag, label):
    if not flag:
        raise ValueError(label)
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):
    return json.loads(f.read_text())
def words(x):
    return [int.from_bytes(row.tobytes(),"little") for row in np.packbits(x,axis=-1,bitorder="little")]
def score(word, masks, rhs):
    return sum((int((word & m).bit_count()) & 1) == int(y) for m,y in zip(masks,rhs))
def put(f,text):
    if f.exists():
        need(f.read_text()==text,f"{f.name} differs from existing cold evidence")
    else:
        t=f.with_suffix(f.suffix+".pending")
        with t.open("x") as o: o.write(text)
        try: os.link(t,f)
        finally: t.unlink()

def run():
    manifest=P/"registration.json"; terminal=P/"complete.json"; inp=P/"inputs.npz"
    reg=load(manifest); old=load(terminal)
    need(reg["raw_sha"]==sha(inp) and old["registration_sha"]==sha(manifest) and tuple(old["cohorts"])==VIEWS
         and tuple(old["caps"])==CAPS,"custody mismatch")
    with np.load(inp,allow_pickle=False) as z:
        a,b,known,truth,active,ids,positive=(z[k] for k in ("A","b","known","truth","active","named","local_starts"))
    need(a.shape==(96,48,81) and b.shape==(96,4,48) and known.shape==truth.shape==(96,4,81)
         and active.shape==(96,81) and ids.shape==(96,) and len(set(ids))==96 and positive.shape==(96,3)
         and np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all() and np.isin(truth,[0,1]).all()
         and np.isin(known,[-1,0,1]).all() and (a.sum(2)==3).all() and (active.sum(1)==24).all()
         and not (a.astype(bool)&~active[:,None,:]).any(),"unexpected synthetic input schema")
    need((b==b[:,:1]).all() and (truth==truth[:,:1]).all(),"not paired input")
    need(((known<0)|(known==truth)).all() and (known[~np.broadcast_to(active[:,None,:],known.shape)]>=0).all(),
         "input contains wrong or missing inert pin")
    n=(known>=0)&active[:,None,:]
    d=(n*a.sum(1)[:,None,:]).sum(2)
    need((n.sum(2)==np.asarray([0,8,8,8])).all() and (d[:,1:]==d[:,1:2]).all(),"did not fix pin count and degree sum")
    nlocal=((a[:,None,:,:]*n[:,:,None,:]).sum(3)==2).sum(2)
    need(np.array_equal(nlocal[:,1:],positive) and (positive[:,2]>=positive[:,0]).all(),"local-start classification")
    masks=[words(row) for row in a]
    for i in range(len(a)):
        t=words(truth[i,:1])[0]
        need(score(t,masks[i],b[i,0])==48,"corrupt target")
        need(score(t^(1<<int(np.flatnonzero(active[i])[0])),masks[i],b[i,0])<48,"flipped-bit control did not fail")
    out=io.StringIO(); wr=csv.writer(out,lineterminator="\n")
    wr.writerow(("method","weights","fit_seed","pin_policy","actual_updates","full_valid","geometries",
                 "satisfied_clauses","clause_denominator"))
    boards=0; row_sha={}; totals={}
    for method,kind,seed in AXES(TYPES,("frozen","long"),SEEDS):
        key=f"{method}-"+("N0-frozen" if kind=="frozen" else "N24-long")+f"-s{seed}"
        p=P/"raw"/f"{key}.npz"; q=load(p.with_suffix(".json"))
        need(q["select"]==sha(manifest) and q["raw_sha"]==sha(p) and len(q["clocks"])==4
             and q["ck"]==reg["pre_draw"]["actors"][key]["sha"],"actor receipt "+key)
        row_sha[key]=q["raw_sha"]
        with np.load(p,allow_pickle=False) as z:
            bits=z["bits"]
            need(bits.shape==(96,4,5,81) and bits.dtype==np.uint8 and np.isin(bits,[0,1]).all()
                 and np.array_equal(z["named"],ids) and tuple(z["caps"])==CAPS
                 and ((known[:,:,None,:]<0)|(bits==known[:,:,None,:])).all(),"return schema "+key)
        scores=np.empty((96,4,5),dtype=np.int16)
        for i in range(len(a)):
            w=words(bits[i].reshape(20,81))
            scores[i]=np.array([score(z,masks[i],b[i,0]) for z in w]).reshape(4,5)
        full=(scores==48).sum(0)
        need(np.array_equal(full,np.asarray(old["report"][key]["full"])) and
             np.allclose(scores.sum(0)/(96*48),np.asarray(old["report"][key]["clauses"]),rtol=0,atol=2e-15),
             "literal witness discrepancy "+key)
        totals[key]=full.tolist(); boards+=scores.size
        for vi,ki in AXES(range(4),range(5)):
            wr.writerow((method,kind,seed,VIEWS[vi],CAPS[ki],full[vi,ki],96,scores[:,vi,ki].sum(),96*48))
    need(boards==34560 and boards==old["binary_board_count"],"incorrect denominator")
    csv_path=P/"recorded-cohorts.csv"; put(csv_path,out.getvalue())
    detail={"source_sha":sha(Path(__file__)), "registration_sha":sha(manifest),"complete_sha":sha(terminal),
            "inputs_sha":sha(inp),"csv_sha":sha(csv_path),"all_recorded_bits":row_sha,"boards":boards,
            "equation_checks":boards*48,"paired_geometries":96,"distinct_active_mask_views":4,
            "observed_more_local_starts":int((positive[:,2]>positive[:,0]).sum()),
            "distinct_placebo_vs_random_eight":int((known[:,2]!=known[:,1]).any(1).sum()),
            "extra_local_starts_by_view":nlocal.mean(0).tolist(),"negative_control_total":96}
    put(P/"independent-regrade.json",json.dumps(detail,sort_keys=True,allow_nan=False)+"\n")
    for method,kind in AXES(TYPES,("frozen","long")):
        selected=np.asarray([v for k,v in totals.items() if k.startswith(method+"-") and kind in k])
        rates=selected[:,:,-1]
        print(method,kind,rates.sum(0).tolist(),rates.tolist())
    print(detail["boards"],detail["equation_checks"],detail["distinct_placebo_vs_random_eight"],sha(P/"independent-regrade.json"))

if __name__=="__main__":
    run()
