"""Equivalent kernels for the historical SAT and XOR adapters. One module per model."""
from dataclasses import dataclass
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from . import vendor as v
from .tasks import Batch

RECIPES = {
    'sat': dict(strm=('base','source'), ebr=('base','source1','source'),
                cram=('base','source','source_lr1')),
    'xor': dict(strm=('compact',), ebr=('compact',), cram=('compact',)),
}


@dataclass(frozen=True)
class Recipe:
    task: str
    model: str
    variant: str

    def __post_init__(self):
        if self.variant not in RECIPES.get(self.task, {}).get(self.model, ()):
            raise ValueError(f'unknown recipe {self}')

    @property
    def multiset(self):
        return self.model == 'ebr' and self.variant == 'source'

    @property
    def full_batch(self):
        return self.model == 'cram' and self.variant.startswith('source')


class Rows(nn.Module):
    """Both tasks tokenize variables. S05 rolling carry stores absolute training row tokens."""
    def __init__(self, task, width, scale=1.):
        super().__init__()
        self.task = task
        self.scale = scale
        if task == 'sat':
            self.proj = nn.Linear(80, width)
            self.pos = nn.Embedding(16, width)
        else:
            self.proj = nn.Linear(60, width, bias=False)
            self.pos = nn.Parameter(torch.empty(16, width))
            nn.init.normal_(self.pos, std=.15)

    def bind(self, batch):
        if batch.inputs.task != self.task:
            raise ValueError('incompatible task')
        dev = self.proj.weight.device
        if getattr(self, '_bound', None) is not batch.inputs or self.flat.device != dev:
            self._bound = batch.inputs
            self.flat = batch.inputs.features.flatten(0, 1).to(dev)
        return (batch.ix[:, None]*16 + torch.arange(16)[None]).to(dev)

    def forward(self, ids):
        pos = .25*self.pos(torch.arange(16, device=ids.device)) if self.task == 'sat' else self.pos
        return (self.proj(self.flat[ids.long()].float()) + pos[None])/self.scale


class STRM(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        self.recipe = recipe
        c = SimpleNamespace(**v.config(recipe.task, recipe.model, recipe.variant))
        d = c.hidden_size
        self.registered = recipe.variant == 'source'
        self.cycles, self.grad_cycles = (15, 5) if self.registered else (4, 2)
        sat = recipe.task == 'sat'
        if sat:
            # S05 first built its old chain embedding, then replaced it. Preserve its RNG draw.
            nn.Embedding(11, d)
            self.blocks = nn.ModuleList(v.EnergyReasoningBlock(c) for _ in range(c.num_layers))
        else:
            self.rows = Rows(recipe.task, d)
            self.block = v.EnergyReasoningBlock(c)
        self.rope = v.RotaryEmbedding2D(d//c.num_heads, 1, 32 if self.registered else 16)
        self.register_buffer('start', torch.randn(d))
        self.register_buffer('rates', torch.logspace(0, -math.log10(49), d))
        self.read = (v.CastedLinear if sat else nn.Linear)(d//2, 2, bias=False)
        self.halt = nn.Linear(d//2, 1)
        if sat:
            self.emb = Rows(recipe.task, d)
        if self.registered:
            self.registers = nn.Parameter(torch.randn(16, d)*.02)

    def forward(self, batch: Batch, cycles):
        rows = self.emb if self.recipe.task == 'sat' else self.rows
        emb = rows(rows.bind(batch))
        if self.registered:
            emb = torch.cat((self.registers.expand(len(emb), -1, -1), emb), 1)
        state = self.start.expand_as(emb)
        rates = self.rates[None, None, :]
        if self.training:
            rates = rates.pow(1.5**torch.empty(len(emb), 1, 1, device=emb.device).uniform_(-1, 1))
        cs = self.rope()
        blocks = self.blocks if self.recipe.task == 'sat' else (self.block,)
        for i in range(cycles):
            with torch.set_grad_enabled(self.training and i >= cycles-self.grad_cycles):
                out = v.rms_norm(state, 1e-5) + emb
                for block in blocks:
                    out = block(cs, out)
                state = state + rates*(out-state)
        slow = v.rms_norm(state[..., state.shape[-1]//2:], 1e-5)
        return self.read(slow[:, -16:]), self.halt(slow[:, 0]).flatten()

    def loss(self, batch, y):
        logits, halt = self(batch, self.cycles)
        free = batch.pins.to(y.device) < 0
        correct = ((logits.argmax(-1) == y) | ~free).all(1).float()
        ce = v.stablemax_cross_entropy(logits, y, free)
        return ce.sum()/free.sum() + .25*F.binary_cross_entropy_with_logits(halt, correct)

    def decode(self, batch, cycles):
        return self(batch, cycles)[0].argmax(-1)


class EBR(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        self.recipe = recipe
        c = v.config(recipe.task, recipe.model, recipe.variant)
        self.cycles, self.segments = c['cycles'], c['halt_max_steps']
        self.width, self.step_size = c['hidden_size'], c['step_size']
        net = v.EnergyReasoner(c)
        net.inner.lm_head = v.CastedLinear(self.width, 2, bias=False)
        net.inner.embed_tokens = Rows(recipe.task, self.width, net.inner.embed_scale)
        self.head = v.LossHead(net, .25)
        self.carry = None

    def loss(self, batch, y):
        ids = self.head.model.inner.embed_tokens.bind(batch)
        data = dict(inputs=ids, labels=y.masked_fill(batch.pins.to(y.device) >= 0, -100))
        if self.segments == 1 or self.carry is None:
            self.carry = self.head.initial_carry(data)
        self.carry, loss, *_ = self.head([], batch=data, carry=self.carry)
        return loss/len(y)

    def decode(self, batch, cycles):
        inner = self.head.model.inner
        ids = inner.embed_tokens.bind(batch)
        shape = (len(ids), 16, self.width)
        # Compact XOR used Gaussian starts. S05 used the author's truncated initializer.
        z = (torch.randn(shape) if self.recipe.task == 'xor'
             else inner.fresh_states(shape, inner.lm_head.weight))
        plan = v.SegmentPlan(cycles=cycles, noise_scale=z.new_tensor(0.),
                             step_size=z.new_tensor(self.step_size))
        for _ in range(self.segments):
            z, logits, _, _ = inner.rollout(z, {'inputs': ids}, plan)
        return logits.argmax(-1)


class CRAM(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        self.recipe = recipe
        self.W0 = nn.Parameter(torch.zeros(120, 2, 2))
        self.D = nn.Parameter(torch.zeros(120, 1280 if recipe.task == 'sat' else 640, 2, 2))
        self.B = nn.Parameter(torch.zeros(16, 2))
        if recipe.task == 'xor':
            for key in ('hbar', 'ebar'):
                self.register_buffer(key, torch.tensor(float('nan')))

    def parameters_dict(self):
        return dict(W0=self.W0, D=self.D, B=self.B)

    def assemble(self, batch):
        if batch.inputs.task != self.recipe.task:
            raise ValueError('incompatible task')
        return v.cg.assemble(self.parameters_dict(), batch.pair_features())

    def loss(self, batch, y):
        if self.recipe.task == 'sat':
            return v.cg.pl_loss(self.parameters_dict(), batch.pair_features().to(y.device), y, 16)
        field = v.cg.fields(v.cg.pair_tensor(self.assemble(batch), 16), self.B, y)
        ce = F.cross_entropy(-field.transpose(1, 2), y, reduction='none')
        free = batch.pins.to(y.device) < 0
        return (ce*free).sum()/free.sum()


def build(recipe):
    return {'strm': STRM, 'ebr': EBR, 'cram': CRAM}[recipe.model](recipe)
