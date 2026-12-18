"""Original, task-specific CRAM decoding policies. The score checker is outside inference."""
import numpy as np
import torch

from .vendor import cg


@torch.no_grad()
def calibrate(net, panel):
    if panel.train is None or panel.inputs.split != 'train':
        raise ValueError('calibrate from training data only')
    sat = net.recipe.task == 'sat'
    highest, own, positive = -float('inf'), 0., 0.
    count = npos = 0
    for ix in panel.train.rows.split(64 if sat else 160):
        batch, y = panel.inputs.batch(ix), panel.train.y[ix]
        k = net.assemble(batch)
        pairs = cg.pair_tensor(k, 16)
        fields = cg.fields(pairs, net.B, y).gather(2, y[..., None]).squeeze(2)
        if sat:
            highest = max(highest, float(cg.energy_t(pairs, net.B, y).max()))
        free = batch.pins < 0
        own += float((fields*free).sum())
        count += int(free.sum())
        positive += float(k.clamp_min(0).sum())
        npos += int((k > 0).sum())
    if not npos or not count:
        raise ValueError('unfitted CRAM scale')
    if sat:
        return dict(theta=.45, tau=highest, ebar=own/count, hbar=positive/npos)
    net.ebar.fill_(own/count)
    net.hbar.fill_(positive/npos)


def sat_policy(net, batch, setting, seed, calibration):
    if calibration is None:
        raise ValueError('SAT CRAM requires training calibration')
    stop, temp = setting.split(':')
    state = dict(calibration)
    if stop == 'cap':
        state['tau'] = -float('inf')
    biases = net.B.double().numpy()
    boards, moves = [], []
    for q, ix in zip(net.assemble(batch).double().numpy(), batch.ix):
        params = dict(arm='full', W0=q, D=np.zeros_like(q), B=biases, **state)
        result = cg.solve(params, np.zeros((1, 120)), samples=1, temperature=float(temp),
                          cap=192, seed=seed+batch.inputs.offset+int(ix), stop='tau')
        boards.append(result['boards'][0, 0])
        moves.append(result['moves'][0, 0])
    return torch.as_tensor(np.array(boards)), torch.as_tensor(moves)


def xor_policy(net, batch, cap):
    """Compact XOR pilot base view. Fixed cap, clamped starts, lowest visited energy."""
    if not (net.hbar > 0 and torch.isfinite(net.ebar)):
        raise ValueError('XOR CRAM requires training calibration')
    pairs = cg.pair_tensor(net.assemble(batch), 16).double()
    bias = net.B.double()
    pins = batch.pins
    free = pins < 0
    y = torch.where(free, (torch.rand(pins.shape) > .5).long(), pins)
    field = cg.fields(pairs, bias, y)
    rows, cols = torch.arange(len(y)), torch.arange(16)
    energy = .5*(field.gather(2, y[..., None])[..., 0]+bias[cols, y]).sum(1)
    best_energy, best = energy.clone(), y.clone()
    temperature = float(net.hbar)*.35
    focus = float(net.ebar)+.45*float(net.hbar)
    for _ in range(cap):
        hot = (field.gather(2, y[..., None])[..., 0] > focus) & free
        available = torch.where(hot.any(1)[:, None], hot, free)
        site = torch.rand(y.shape).masked_fill(~available, -1.).argmax(1)
        local = field[rows, site]
        noise = -torch.log(-torch.log(torch.rand(len(y), 2).clamp(1e-7, 1-1e-7)))
        new, old = (-local/temperature + noise).argmax(-1), y[rows, site]
        energy += local[rows, new]-local[rows, old]
        idx = (rows[:, None], cols[None, :], site[:, None], slice(None))
        field += pairs[idx+(new[:, None],)]-pairs[idx+(old[:, None],)]
        y[rows, site] = new
        better = energy < best_energy
        best = torch.where(better[:, None], y, best)
        best_energy = torch.where(better, energy, best_energy)
    return best, torch.full((len(y),), cap)
