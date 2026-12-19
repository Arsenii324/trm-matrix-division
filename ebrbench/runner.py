"""CPU evaluation. Preserves study chunking, draw order, and distinct units of work."""
from dataclasses import dataclass
import numpy as np
import torch

from .decoders import sat_policy, xor_policy
from .training import xor_seed


@dataclass(frozen=True)
class Result:
    bits: np.ndarray
    work: np.ndarray
    unit: str


@torch.no_grad()
def predict(net, inputs, seed, setting, calibration=None):
    if inputs.task != net.recipe.task:
        raise ValueError('wrong task')
    if next(net.parameters()).device.type != 'cpu':
        raise ValueError('use a CPU model for reference decoding')
    model = net.recipe.model
    sat = inputs.task == 'sat'
    if sat:
        valid = ['tau:0.35','cap:0.35','tau:2.0','cap:2.0'] if model=='cram' else ['native']
    elif model == 'trm':
        valid = [net.cycles]
    else:
        valid = [32,96,192] if model=='cram' else [4,8]
    if setting not in valid:
        raise ValueError(f'unknown decoding setting {setting}')
    was_training = net.training
    predictions, work = [], []
    n = len(inputs.pins)
    try:
        net.eval()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            for ix in torch.arange(n).split(48 if sat else 160):
                batch = inputs.batch(ix)
                if not sat:
                    torch.random.default_generator.manual_seed(xor_seed('evaluation', seed, 'b', int(ix[0]), n))
                if model == 'cram':
                    bits, costs = (sat_policy(net, batch, setting, seed, calibration) if sat
                                   else xor_policy(net, batch, setting))
                else:
                    cycles = net.cycles if sat else setting
                    bits = net.decode(batch, cycles)
                    costs = torch.full((len(ix),), cycles*getattr(net, 'segments', 1))
                pins = batch.pins
                predictions.append(torch.where(pins >= 0, pins, bits).numpy().astype(np.uint8))
                work.append(costs.numpy())
    finally:
        net.train(was_training)
    unit = dict(strm='recurrent calls', trm='block calls', ebr='energy gradients', cram='site proposals')[model]
    return Result(np.concatenate(predictions), np.concatenate(work), unit)
