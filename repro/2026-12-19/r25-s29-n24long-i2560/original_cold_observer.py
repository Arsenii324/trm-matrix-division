"""Read-only, NumPy-only literal witness replay for the sealed R25 s29 n24 observers."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
A=("strm","attention","pairs"); E=(160,320,640,1280,2560); M=(36,42,48)
V=("none","one-third","two-thirds"); K=(8,16,24,28,32,36,48,64,96,128)
SEX=(29,24); B=8
def H(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def J(p):return json.loads(p.read_bytes())
def need(c,e):
    if not c:raise RuntimeError(e)
def r0(n):return np.random.default_rng(np.random.SeedSequence([*SEX,n]))
def load_bank(b):
    meta=J(b/"registration.json"); banks={}
    for role,size in (("train",1024),("dev",96)):
        banks[role]={}
        for m in M:
            d=meta["roles"][role][f"n24-m{m}"]; p=b/d["filename"]
            need(p.name==f"{role}-n24-m{m}.npz" and p.parent==b and H(p)==d["sha"],"role or SHA drift")
            with np.load(p,allow_pickle=False) as f:
                x={k:f[k] for k in ("A","b","known","ids","truth","active")}
            a,rhs,known,ids,truth,active=[x[k] for k in ("A","b","known","ids","truth","active")]
            need(a.shape==(size,m,81) and rhs.shape==(size,m) and known.shape==(size,3,81) and truth.shape==(size,81)
                 and active.shape==(size,81) and np.all(active.sum(1)==24) and len(ids)==len(set(ids))==size
                 and np.all(a.sum(2)==3) and np.all(((known>=0)&active[:,None,:]).sum(2)==[0,8,16])
                 and not (a.astype(bool)&~active[:,None,:]).any() and np.all(known[~np.broadcast_to(active[:,None,:],known.shape)]==0)
                 and not bool((truth[~active]!=0).any())
                 and np.all((known<0)|(known==truth[:,None,:])),"unexpected ternary/pin shape or truth")
            banks[role][m]=x
    disjoint={}
    for m in M:
        def incidence(x):
            p=np.packbits(x["A"],axis=-1,bitorder="little")
            return {b"".join(sorted(row.tobytes() for row in grid)) for grid in p}
        a=banks["train"][m]; b0=banks["dev"][m]
        disjoint[m]={"named_overlap":len(set(a["ids"])&set(b0["ids"])),
                     "literal_row_order_invariant_incidence_overlap":len(incidence(a)&incidence(b0))}
        need(not any(disjoint[m].values()),"train and dev are not physically disjoint as registered")
    return banks,disjoint
def tape(b):
    mr=r0(65082199); vr=r0(65082200)
    mm=np.concatenate([mr.permutation([36,42,48,48,48]) for _ in range(512)])
    vv=np.concatenate([vr.permutation([0]*10+[1]*7+[2]*3) for _ in range(1024)]).reshape(-1,B)
    k=r0(65082201).integers(28,37,2560); z=r0(65082202).integers(1<<63,size=2560)
    rr=r0(65082198)
    obs={m:np.zeros((len(b[m]["A"]),3),np.int32) for m in M}
    dig=hashlib.sha256(); ages={}
    for i,(m,v,k0,z0) in enumerate(zip(mm,vv,k,z,strict=True),start=1):
        ids=rr.choice(len(obs[m]),B,replace=False)
        dig.update(np.asarray((m,*ids,*v,k0,z0),dtype="<i8").tobytes())
        if i<=max(E):
            for ix,vi in zip(ids,v,strict=True):obs[m][ix,vi]+=1
        if i in E:ages[i]={int(m):x.copy() for m,x in obs.items()}
    for age in E:
        need(sum(x.sum() for x in ages[age].values())==8*age,"physical presentations mismatched")
    return dig.hexdigest(),ages
def selected(ids,role,m):
    tag=b"R25-train-held-apart-monitor-v1:" if role=="train" else b"R25-DEV-first-v1:"
    k=tag+str(m).encode()+b":"
    return np.asarray(sorted(range(len(ids)),key=lambda i:hashlib.sha256(k+bytes(ids[i])).digest())[:48])
def audit(root,bank,stagebase,dest,actors,ages,strict):
    banks,disjoint=load_bank(bank); tb,seen=tape(banks["train"])
    reg=H(bank/"registration.json"); rows=[]; exposure_rows=[]; logical=0; raw_ref={}; clocks={}
    for actor in actors:
        tag=f"{actor}-n24-long-s29-lr1.0-anchored-g8"
        for e in ages:
            d=root/"evidence/metric-observers"/tag/f"i{e}"
            side=stagebase/tag/f"stage-{e}.json"
            if not d.exists() or not all((d/f"{r}-fixed-48.{f}").is_file() for r in ("train","dev") for f in ("json","npz")):
                need(not strict,f"missing original receipt: {tag} {e}")
                continue
            stage=J(side); mf=stage["manifest"]; evt=J(root/"events"/f"{actor}-{e}.json"); sh=H(side)
            need(stage["steps"]==e and stage["last_update"]["steps"]==e and stage["weights"]==evt["weights_sha"] and mf["tape_sha"]==tb
                 and mf["data_sha"]==reg and mf["actor"]==actor and mf["n"]==24 and mf["seed"]==29 and mf["tape"]=="long"
                 and evt["stage_sha"]==sh and evt["phase"]=="sealed","wrong native checkpoint/role/tape")
            clocks[f"{actor}:{e}"]={"observer_wall_s":evt["wall_s"],"stage_sha":sh,"weights_sha":stage["weights"]}
            for role in ("train","dev"):
                p=d/f"{role}-fixed-48.json"; f=p.with_suffix(".npz"); j=J(p)
                need(evt["files"][p.name]==H(p) and evt["files"][f.name]==H(f)==j["raw_sha"] and H(side)==j["native_stage_sha"]
                     and j["role"]==role and j["seed"]==29 and j["opt_steps"]==e and j["registration"]==reg and j["weight_sha"]==stage["weights"]
                     and j["shape_stage_manifest_sha"]==tb and j["trained_formula_draws"]==B*e and j["K"]==list(K)
                     and j["optimizer_clock_counts"]==stage["last_update"] and j["first_optimizer_call"]==stage["first_update"]
                     and j["held_opened"] is False and j["alpha"]=={"strm":0,"attention":64,"pairs":48}[actor],"wrong role/clock/custody")
                raw_ref[f"{actor}:{e}:{role}"]={p.name:H(p),f.name:H(f)}
                with np.load(f,allow_pickle=False) as raw:
                    need(all(raw[f"m{m}--caps"].tolist()==list(K) for m in M),"raw per-m cap order")
                    for m in M:
                        x0=banks[role][m]; ix=selected(x0["ids"],role,m)
                        x={k:vv[ix] for k,vv in x0.items()}
                        need(np.array_equal(raw[f"m{m}--ids"],x["ids"]),"raw ordered selected identities changed")
                        ii=x["A"].nonzero()[2].reshape(48,m,3)
                        known=x["known"]; truth=x["truth"]
                        start=None
                        for vi,v in enumerate(V):
                            k=f"m{m}--{v}-"
                            board=np.unpackbits(raw[k+"packed_boards"],axis=-1,bitorder="little",count=81)
                            need(board.shape==(48,10,81) and np.all((known[:,vi,None,:]<0)|(board==known[:,vi,None,:])),"raw shape/inference pins")
                            # Different arithmetic than the official int16 matrix multiply.
                            p0,p1,p2=(board[np.arange(48)[:,None,None],np.arange(10)[None,:,None],ii[:,None,:,u]] for u in range(3))
                            clauses=((p0^p1^p2)==x["b"][:,None,:]); ex=clauses.all(2)
                            free=known[:,vi]<0; agree=(board==truth[:,None,:])&free[:,None,:]
                            need(np.array_equal(ex,raw[k+"exact"]) and np.array_equal(ex,(board==truth[:,None,:]).all(2))
                                 and np.array_equal(clauses.sum(2),raw[k+"sample_clause_counts"])
                                 and np.array_equal(agree.sum(2),raw[k+"sample_free_counts"]),"grade or uniqueness disagree")
                            goes=j["cells"][str(m)][v]; clock=goes["native_clock"]
                            if start is None:start=clock["start_sha"]
                            need(start==clock["start_sha"] and clock["microsteps"]==128 and clock["batch"]==8 and clock["n_chains"]==1
                                 and clock["physical_module_calls"]==768,"not one stable same-start physical trajectory")
                            ex_c=ex.sum(0).tolist(); cl=clauses.sum((0,2)).tolist(); bit=agree.sum((0,2)).tolist(); bit_n=int(free.sum())
                            need((goes["geometries"],goes["whole"],goes["clauses_hit"],goes["clauses_total"],goes["free_bits_hit"],goes["free_bits_total"])==
                                 (48,ex_c,cl,48*m,bit,bit_n)
                                 and goes["last_to_next_lost"]==(ex[:,:-1]&~ex[:,1:]).sum(0).tolist()
                                 and goes["last_to_next_gained"]==(~ex[:,:-1]&ex[:,1:]).sum(0).tolist(),"aggregates/transitions disagree")
                            for i,k0 in enumerate(K):
                                rows.append([actor,e,role,m,v,vi*8,k0,48,ex_c[i],cl[i],48*m,bit[i],bit_n])
                            ep=goes["depends_on_recorded_exposure"]
                            if role=="train":
                                q=seen[e][m][ix]; seen_any=q.sum(1)>0; seen_view=q[:,vi]>0
                                need(ep["sum_exact_view_draws"]==int(q[:,vi].sum()),"exact input presentations disagree")
                                for g,mask in zip(("named_seen_any_view","exact_input_seen","named_never_seen","exact_input_unseen"),
                                                  (seen_any,seen_view,~seen_any,~seen_view),strict=True):
                                    y=int(mask.sum()); w=ex[mask].sum(0).tolist(); u=clauses[mask].sum((0,2)).tolist()
                                    z=agree[mask].sum((0,2)).tolist(); n=int(free[mask].sum())
                                    need(ep[g]==dict(geometries=y,exact=w,satisfied_clauses=u,free_bits_hit=z,free_bits_total=n),"seen/not seen stratum mismatch")
                                    for i,k0 in enumerate(K):exposure_rows.append([actor,e,m,v,vi*8,k0,g,y,w[i],u[i],y*m,z[i],n])
                            else:need(not ep,"DEV should not have a model training exposure ledger")
                            logical+=len(ex.ravel())
    dest.mkdir(parents=True,exist_ok=False)
    cols="actor optimizer_steps role clauses observed_view observed_active eval_K geometries exact clause_hits clause_denominator free_hits free_denominator"
    for name,cc,payload in (("counts.csv",cols,rows),("exposure.csv",cols.replace("role ","").replace("geometries","exposure_group geometries"),exposure_rows)):
        with (dest/name).open("x",newline="") as o:
            w=csv.writer(o);w.writerow(cc.split());w.writerows(payload)
    proof=dict(status="pass",literal_words=logical,rows=len(rows),exposure_rows=len(exposure_rows),caps=list(K),
       phase_ages=list(ages),models=list(actors),allowed_roles=["train","dev"],distinctness=disjoint,
       retained_clocks=clocks,raw_file_hashes=raw_ref,data_registration=reg,algorithm="three-address literal XOR; no model/label used during inference; post-hoc grading only",
       draw_tape=tb,counts_sha=H(dest/"counts.csv"),exposure_sha=H(dest/"exposure.csv"))
    (dest/"COLD.json").write_text(json.dumps(proof,sort_keys=True,indent=2)+"\n")
    print("R25_COLD_PASS",logical,len(rows),len(exposure_rows),H(dest/"COLD.json"))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True);p.add_argument("--stages",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--actors",nargs="+",choices=A,default=A);p.add_argument("--ages",nargs="+",type=int,choices=E,default=E)
    p.add_argument("--partial",action="store_true");q=p.parse_args()
    audit(q.root,q.input,q.stages,q.out,q.actors,q.ages,not q.partial)
if __name__=="__main__":main()
