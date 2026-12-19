"""One optimizer update. A recipe owns data sampling, label grouping and schedule."""
import hashlib
import math
import numpy as np
import torch

from . import vendor
from .models import build


def xor_seed(*parts):
    return int.from_bytes(hashlib.blake2b(repr(parts).encode(), digest_size=8).digest(), 'little')


class Trainer:
    def __init__(self, recipe, panel, seed, device='cpu'):
        if panel.train is None or panel.inputs.task != recipe.task or panel.inputs.split != 'train':
            raise ValueError('need matching training panel')
        self.inputs, self.labels = panel.inputs, panel.train
        self.recipe = recipe
        torch.manual_seed(seed)
        self.model = build(recipe).to(device)
        self.device = device
        self.step = 0
        self.rng = np.random.default_rng(seed if recipe.task=='sat' else xor_seed('training', seed))
        self.eligible = self.labels.rows.numpy()
        self.opt, self.peak = self.optimizer()

    def optimizer(self):
        r = self.recipe
        params = list(self.model.parameters())
        if r.model == 'cram':
            lr = (1. if r.variant=='source_lr1' else 10.) if r.full_batch else (.04 if r.task=='xor' else .07)
            return torch.optim.SGD(params, lr=lr, momentum=.9 if r.full_batch else .5), lr
        if r.variant.startswith('source'):
            if r.model=='strm':
                params = [{'params':[p for p in params if p.ndim>=2], 'weight_decay':.7},
                          {'params':[p for p in params if p.ndim<2], 'weight_decay':0.}]
            return torch.optim.AdamW(params, lr=.0004, weight_decay=.1, betas=(.9,.95)), .0004
        lr = .0014 if r.variant == 'compact' else .0012
        return torch.optim.AdamW(params, lr=lr, weight_decay=.01), lr

    def rate(self, i):
        if self.recipe.variant == 'compact':
            return self.peak*(.2+.8*(.5+.5*math.cos(math.pi*(i-1)/960)))
        if self.recipe.full_batch:
            return self.peak*.5*(1+math.cos(math.pi*(i-1)/64))
        if self.recipe.variant!='base':
            return self.peak*((.1+.9*(1+math.cos(math.pi*max(0,i-80)/1120))/2)*min(1,i/80))
        return self.peak*(.15+.85*(1+math.cos(math.pi*(i/1200)))/2)

    def batches(self):
        if self.recipe.full_batch:
            for ix in self.labels.rows.split(128):
                yield ix, self.labels.y[ix]
        elif self.recipe.multiset:
            selected = self.rng.choice(self.eligible, size=12, replace=False)
            labels = []
            for row in selected:
                q = self.labels.pool[row]
                q = q[q[:,0] >= 0]
                labels.extend(q[self.rng.choice(len(q), size=4, replace=len(q)<4)])
            yield torch.tensor(np.repeat(selected,4)), torch.tensor(np.asarray(labels)).long()
        else:
            ix = torch.tensor(self.rng.choice(self.eligible, 48, replace=True))
            yield ix, self.labels.y[ix]

    def update(self):
        r = self.recipe
        if self.step >= (960 if r.variant == 'compact' else 64 if r.full_batch else 1200):
            raise ValueError('past the registered training horizon')
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        rate = self.rate(self.step+1)
        for group in self.opt.param_groups:
            group['lr'] = rate
        total = 0.
        for ix,y in self.batches():
            z = self.model.loss(self.inputs.batch(ix), y.to(self.device))
            if r.full_batch:
                z = z*len(ix)/len(self.eligible)
            z.backward()
            total += z.item()
        if not math.isfinite(total):
            raise FloatingPointError((self.step, total))
        if r.model!='cram' or r.task=='xor':
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.opt.step()
        if r.model=='cram' and not r.full_batch:
            with torch.no_grad():
                for p in self.model.parameters():
                    p.copy_(vendor.cg.soft_threshold(p, rate*1e-4))
        self.step += 1
        return total
