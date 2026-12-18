"""Explicit compatibility operations for the S05 Mac training loop, isolated per process."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import os

import torch

from . import vendor
from models import energy, losses, sxm

_stablemax = losses.stablemax_cross_entropy


def _cpu_ce(logits, labels, valid_mask):
    return _stablemax(logits.cpu(), labels.cpu(), valid_mask.cpu()).float().to(logits.device)


def _sets(inputs, labels, maximum):
    return sxm.solution_sets(inputs.cpu(), labels.cpu(), maximum).to(inputs.device)


def _reverse(logits, sets, labels, inputs, fraction):
    result = sxm.reverse_sxm_targets(logits.cpu(), sets.cpu(), labels.cpu(), inputs.cpu(), fraction)
    return tuple(z.to(logits.device) for z in result)


def contiguous_upstream(module, args, output):
    # A sum supplies an expanded all-ones gradient. MPS 2.8 misreads its stride in linear backward.
    if output.requires_grad:
        output.register_hook(lambda grad: grad.contiguous())


class _EnergyOps:
    """Expose the two small matrix decompositions on CPU without replacing torch.linalg globally."""
    class linalg:
        @staticmethod
        def pinv(x):
            return torch.linalg.pinv(x.cpu()).to(x.device)

        @staticmethod
        def matrix_rank(x):
            return torch.linalg.matrix_rank(x.cpu()).to(x.device)

    def __getattr__(self, key):
        return getattr(torch, key)


@contextmanager
def hybrid(net):
    """Use only for one training process. Vendor imports are restored even on error."""
    if os.getenv('PYTORCH_ENABLE_MPS_FALLBACK')=='1':
        raise RuntimeError('disable general MPS fallback for the measured path')
    if net.recipe.task != 'sat' or next(net.parameters()).device.type != 'mps':
        raise ValueError('only the SAT MPS training path was checked')
    with ExitStack() as stack:
        if net.recipe.model != 'cram':
            for module in (vendor, losses, energy):
                stack.enter_context(patch.object(module, 'stablemax_cross_entropy', _cpu_ce))
        if net.recipe.model == 'ebr':
            stack.enter_context(patch.object(energy, 'solution_sets', _sets))
            stack.enter_context(patch.object(energy, 'reverse_sxm_targets', _reverse))
            stack.enter_context(patch.object(energy, 'torch', _EnergyOps()))
            head = net.head.model.inner.level.energy.energy_head.output
            stack.enter_context(head.register_forward_hook(contiguous_upstream))
        yield
