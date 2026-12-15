"""Frozen hybrid JSC NeuraLUT members. All IDs are zero-based."""
import itertools
import math
import random
from numbers import Integral

import torch
from torch.nn.functional import cross_entropy

from ensemble import AveragingJetNeqModel


def _check(model):
    if not isinstance(model, AveragingJetNeqModel) or not (
        model.shared_input_layer and model.shared_output_layer
        and model.model_config.get('width_n') and not model.is_verilog_inference
    ):
        raise ValueError('Expected a hybrid JSC NeuraLUT ensemble')
    if any(m.training or getattr(m, 'is_lut_inference', False)
           or getattr(m, 'is_bin_output', False) for m in model.modules()):
        raise ValueError('Use eval() and floating quantized outputs')
    mask = model.output_quant_layer.fc.mask()
    if not torch.equal(mask, torch.eye(model.num_models * model.output_length, device=mask.device)):
        raise ValueError('Cross-channel connections invalidate cached subsets')


def _ids(ids, n):
    ids = tuple(ids)
    if not ids or any(isinstance(i, bool) or not isinstance(i, Integral)
                      or not 0 <= i < n for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Use distinct, in-range member IDs and retain at least one')
    return sorted(map(int, ids))


@torch.no_grad()
def member_outputs(model, x):
    """Individual scores after shared routing, member computation and requantization."""
    _check(model)
    return model.hybrid_outputs(x)


def subset_logits(scores, ids, aggregation):
    """Canonical order keeps FP summation order independent of caller ordering."""
    if scores.ndim != 3 or aggregation not in ('mean', 'sum'):
        raise ValueError('Expected [batch, member, class] and explicit mean or sum')
    ids = _ids(ids, scores.size(1))
    total = scores[:, ids, :].sum(1)
    return total / len(ids) if aggregation == 'mean' else total


@torch.no_grad()
def slice_model(model, ids):
    """Construct a smaller deployable-shape CPU model using only trained channels."""
    _check(model)
    ids = _ids(ids, model.num_models)
    config = dict(model.model_config, ensemble_size=len(ids), gpu=False)
    with torch.random.fork_rng(devices=[]):
        small = AveragingJetNeqModel(config, len(ids))
    for dest, i in zip(small.ensemble[1:-1], ids):
        dest.load_state_dict(model.ensemble[i+1].state_dict())

    def channels(width):
        return [i*width + j for i in ids for j in range(width)]

    # Each retained member owns input rows, but still sees the full original input.
    rows = channels(model.input_length)
    state = model.input_quant_layer.state_dict()
    for key in ('fc.weight', 'fc.bias', 'fc.mask.mask'):
        state[key] = state[key][rows]
    small.input_quant_layer.load_state_dict(state)

    # The output map is diagonal. BN parameters and statistics are per channel.
    rows = channels(model.output_length)
    state = model.output_quant_layer.state_dict()
    for key in ('fc.weight', 'fc.mask.mask'):
        state[key] = state[key][rows][:, rows]
    state['fc.bias'] = state['fc.bias'][rows]
    for key in ('weight', 'bias', 'running_mean', 'running_var'):
        name = 'output_quant.pre_transforms.0.' + key
        state[name] = state[name][rows]
    small.output_quant_layer.load_state_dict(state)
    return small.eval().requires_grad_(False)


def tie_split_accuracy(scores, labels):
    """Fraction correct with uniform top-tie credit, over rows, optionally per member."""
    if scores.ndim not in (2, 3) or labels.shape != (len(scores),) or not len(scores):
        raise ValueError('Expected nonempty [rows, (members,) classes] and row labels')
    top = scores == scores.amax(-1, keepdim=True)
    # Integer units make equal fractional totals tie exactly (60 units for five classes).
    units = math.lcm(*range(1, scores.size(-1)+1))
    true = top[torch.arange(len(labels), device=labels.device), ..., labels]
    credit = true * (units // top.sum(-1))
    return credit.sum(0).double() / (len(labels)*units)


@torch.no_grad()
def selections(scores, labels, aggregation, random_seeds, retained_size=None):
    """Nested retained sets on pruning rows only. Do not pick a best random seed."""
    if not torch.isfinite(scores).all() or len(labels) != len(scores) or len(labels) == 0:
        raise ValueError('Invalid selection batch')
    members = list(range(scores.size(1)))
    accuracy = tie_split_accuracy(scores, labels)
    order = sorted(members, key=lambda i: (-accuracy[i].item(), i))

    def prefixes(order):
        return [sorted(order[:k]) for k in range(1, len(order)+1)]

    paths = {'accuracy': prefixes(order)}
    for seed in random_seeds:
        paths[f'random-{seed}'] = prefixes(random.Random(seed).sample(members, len(members)))

    def loss(ids):
        return cross_entropy(subset_logits(scores, ids, aggregation), labels).item()

    retained = members
    greedy = [retained]
    while len(retained) > 1:
        # Current loss is common to all candidate deltas. Ties remove the lowest ID.
        choices = [retained[:j] + retained[j+1:] for j in range(len(retained))]
        retained = min(choices, key=loss)
        greedy.append(retained)
    paths['greedy'] = greedy[::-1]
    if len(members) == 4:
        paths['exhaustive'] = [list(ids) for k in range(1, 5)
                               for ids in itertools.combinations(members, k)]
    elif retained_size is not None:
        if not 1 <= retained_size <= len(members):
            raise ValueError('Invalid retained size')
        paths['exhaustive'] = [list(ids) for ids in itertools.combinations(members, retained_size)]
    return paths
