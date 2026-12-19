"""Instrument the original train_batch calls. Retain the published optimizer schedule and training depth."""
from original import HERE, DATA, REV
import argparse, csv, hashlib, json, time, math
from pathlib import Path
import torch
from utils.config import compose_config
from pretrain import seed_everything, create_dataloader, _build_train_state, train_batch

def digest(model):
    h = hashlib.sha256()
    for name,p in model.named_parameters():
        assert torch.isfinite(p).all()
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def pilot(n, a):
    root=a.out/f'gc{n}_d{a.depth}'
    root.parent.mkdir(parents=True,exist_ok=True)
    full, fullraw=compose_config(f'train/graph_coloring_{n}',[])
    overrides=[f'dataset.data_path={DATA}/graph-coloring-{n}',f'global_batch_size={a.batch}',
               'arch.energy_compile=false','arch.descent_wrapper_compile=false','arch.forward_dtype=float32',
               'wandb_mode=disabled',f'arch.halt_max_steps={a.depth}']
    config, raw=compose_config(f'train/graph_coloring_{n}',overrides)
    assert config.load_checkpoint is None and 0<a.steps<=config.max_steps
    seed_everything(config.seed)
    loader,meta=create_dataloader(config,'train',test_set_mode=False,epochs_per_iter=config.train_epochs_per_iter,
                                  global_batch_size=a.batch)
    state=_build_train_state(config,meta,torch.device('cpu'),0,1)
    assert state.step==0 and state.carry is None and state.total_steps==70000
    state.model.train()
    initial=digest(state.model)
    arch=state.model.model.config
    assert (arch.hidden_size,arch.cycles,arch.grad_cycles,arch.explore_k,arch.late_nearest_ce_steps,
            arch.noisy_solution_init,arch.halt_max_steps)==(512,21,7,2,3,True,a.depth)
    inner=state.model.model.inner
    explore=inner.explore
    previous=None
    seen=set()
    stats={}
    # Inspect the actual latent passed to forward SXM after reset and noisy initialization.
    def inspect(z, data, plan, reset, alpha):
        assert not z.requires_grad and z.grad_fn is None and alpha is not None
        keep=~reset
        assert 'rank_label_set' in data
        if previous is None:
            assert reset.all()
        else:
            assert torch.equal(keep,~previous['halted'])
            assert torch.equal(z[keep],previous['z'][keep])
            for k in ('inputs','labels','rank_label_set'):
                assert torch.equal(data[k][keep],previous[k][keep])
            assert torch.equal(inner._challenger_z[:,keep],previous['challenger'][:,keep])
        for row in data['inputs'][reset].tolist():
            seen.add(tuple(row))
        stats.update(continued=int(keep.sum()),fresh=int(reset.sum()),detached=True,
                     same_latent_checked=int(keep.sum()),unique_graphs_so_far=len(seen))
        return explore(z,data,plan,reset,alpha)
    inner.explore=inspect
    count=sum(p.numel() for p in state.model.parameters())
    print(n, count, 'parameters, from scratch, starting', initial, flush=True)
    start=time.perf_counter()
    rows=[]
    with root.with_suffix('.csv').open('w',newline='') as f:
        for _,batch,bs in loader:
            t=time.perf_counter()
            stats.clear()
            assert bs==a.batch
            metrics=train_batch(config,state,batch,bs)
            state.ema_helper.update(state.model)
            c=state.carry
            z=c.inner_carry.z
            assert not z.requires_grad and z.grad_fn is None and torch.isfinite(z).all()
            assert not inner._challenger_z.requires_grad and inner._challenger_z.grad_fn is None
            expected=(torch.zeros_like(c.steps) if previous is None else
                      torch.where(previous['halted'],0,previous['steps']))
            assert torch.equal(expected+1,c.steps)
            assert int(c.steps.max())<=a.depth
            assert stats['continued']+stats['fresh']==bs
            previous=dict(z=z.clone(),steps=c.steps.clone(),halted=c.halted.clone(),
                          challenger=inner._challenger_z.clone(),**{k:v.clone() for k,v in c.current_data.items()})
            active=hashlib.sha256(c.current_data['inputs'].numpy().tobytes()).hexdigest()
            offered=hashlib.sha256(batch['inputs'].numpy().tobytes()+batch['labels'].numpy().tobytes()).hexdigest()
            loss=metrics['train/total_loss']
            assert math.isfinite(loss) and metrics['train/lr']>0
            row=dict(step=state.step,seconds=round(time.perf_counter()-t,4),total_loss=loss,lr=metrics['train/lr'],
                     **stats,halted=int(c.halted.sum()),**{f'segment_{d}':int((c.steps==d).sum()) for d in range(1,5)},
                     offered_sha256=offered,active_sha256=active)
            if not rows:
                w=csv.DictWriter(f, fieldnames=row)
                w.writeheader()
            w.writerow(row)
            rows.append(row)
            f.flush()
            if state.step<=4 or state.step%4==0:
                print(f'GC{n} D{a.depth} step {state.step}/{a.steps}, {row["seconds"]}s, loss {loss:.4f}, '
                      f'continued {row["continued"]}, segments {c.steps.tolist()}',flush=True)
            if state.step==a.steps: break
    seconds=time.perf_counter()-start
    del inner.explore
    final=digest(state.model)
    assert state.step==a.steps and final!=initial
    result=dict(nodes=n,revision=REV,source='random_init',torch_version=str(torch.__version__),seed=config.seed,
                device='cpu',threads=a.threads,parameters=count,updates=state.step,train_graphs_available=meta.total_groups,
                train_graphs_used=len(seen),train_rows_available=meta.total_samples,training_seconds=round(seconds,2),
                segment_histogram=[sum(x[f'segment_{d}'] for x in rows) for d in range(1,5)],
                carried_and_verified=sum(x['continued'] for x in rows),initial_sha256=initial,final_sha256=final,
                cpu_overrides=[v if not v.startswith('dataset.') else f'dataset.data_path=data/graph-coloring-{n}' for v in overrides],
                author_config=fullraw)
    root.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(n,'completed',result['segment_histogram'],result['carried_and_verified'],'carried',seconds,'seconds')
    if a.save:
        raw['dataset']['data_path']=f'data/graph-coloring-{n}'
        torch.save(dict(model=state.model.state_dict(),ema={'shadow':state.ema_helper.state_dict()},
                        step=state.step,config=raw),root.with_suffix('.pth'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nodes',nargs='+',type=int,choices=[8,10],default=[8,10])
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--depth',type=int,choices=[1,4],default=4)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--out',type=Path,default=HERE/'pilot')
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    for n in a.nodes: pilot(n,a)
