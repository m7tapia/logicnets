import itertools
import json
import unittest
from argparse import Namespace
from pathlib import Path

import torch
from torch.nn import functional as F

import baseline
from check_luts import check
from members import member_outputs, selections, slice_model, subset_logits


def fixture(n=4):
    config = baseline.config(Namespace(mnist=False, members=n, member_bits=2,
                                       seed=17, aggregation='mean', epochs=1, limit=0))
    model = baseline.build(config)
    # Exercise learned, non-uniform channel scales, biases and running statistics.
    with torch.no_grad():
        model(torch.randn(64, 16))
        bn = model.output_quant_layer.output_quant.pre_transforms[0]
        bn.weight.uniform_(.5, 2)
        bn.bias.uniform_(-1, 1)
        bn.running_var.uniform_(.5, 2)
    return model.eval()


class MemberTests(unittest.TestCase):
    @torch.no_grad()
    def verify(self, model, subsets):
        x = torch.randn(51, 16, generator=torch.Generator().manual_seed(19))
        before = {k: t.clone() for k, t in model.state_dict().items()}
        scores = member_outputs(model, x)
        # Independent forward, including the diagonal map, eval BN and integer quantizer.
        routed = model.input_quant_layer(x)
        raw = torch.cat([net(routed[:, i*16:(i+1)*16])
                         for i, net in enumerate(model.ensemble[1:-1])], dim=1)
        shared = model.output_quant_layer
        scaled = raw * shared.fc.weight.diagonal() + shared.fc.bias
        quant = shared.output_quant
        bn = quant.pre_transforms[0]
        norm = F.batch_norm(scaled, bn.running_mean, bn.running_var, bn.weight, bn.bias, eps=bn.eps)
        scale, bits = quant.get_scale_factor_bits()
        self.assertEqual(int(bits), 2)
        expected = (norm/scale).round().clamp(-2, 1)*scale
        torch.testing.assert_close(scores.flatten(1), expected, atol=0, rtol=0)
        self.assertGreater(scores.std().item(), 0)
        all_ids = range(model.num_models)
        torch.testing.assert_close(subset_logits(scores, all_ids, 'sum'), model(x), atol=0, rtol=0)
        torch.testing.assert_close(subset_logits(scores, all_ids, 'mean'), baseline.logits(model, x),
                                   atol=0, rtol=0)
        for ids in subsets:
            small = slice_model(model, reversed(ids))
            self.assertEqual(len(small.ensemble), len(ids)+2)
            self.assertEqual(small.input_quant_layer.fc.out_features, 16*len(ids))
            self.assertEqual(small.output_quant_layer.fc.in_features, 5*len(ids))
            torch.testing.assert_close(member_outputs(small, x), scores[:, ids, :], atol=0, rtol=0)
            torch.testing.assert_close(baseline.logits(small, x), subset_logits(scores, ids, 'mean'),
                                       atol=0, rtol=0)
            torch.testing.assert_close(small(x), subset_logits(scores, ids, 'sum'), atol=0, rtol=0)
            small.input_quant_layer.fc.weight.zero_()
            small.ensemble[1].module_list[0].fc1.weight.zero_()
        for k, t in model.state_dict().items():
            torch.testing.assert_close(before[k], t, atol=0, rtol=0)

    def test_physical_subsets(self):
        self.verify(fixture(), [(1,), (0, 3), (0, 1, 3)])
        self.verify(fixture(16), [(1, 5, 9, 13), (0, 14, 15)])

    @unittest.skipUnless(Path('runs/xs4-8766/best.pt').exists(), 'optional pilot checkpoint')
    def test_archived_xs4(self):
        state = torch.load('runs/xs4-8766/best.pt', map_location='cpu', weights_only=True)
        model = baseline.build(json.loads(state['config'])).eval()
        model.load_state_dict(state['weights'])
        self.verify(model, [s for k in range(1, 5) for s in itertools.combinations(range(4), k)])

    def test_reject_invalid_cache_and_ids(self):
        m = fixture()
        x = torch.randn(3, 16)
        for ids in ([], [2, 2], [True], [-1], [4], [.5]):
            with self.assertRaises(ValueError):
                slice_model(m, ids)
        with self.assertRaises(ValueError):
            member_outputs(m.train(), x)
        m.eval().output_quant_layer.fc.mask.mask[0, 1] = 1
        with self.assertRaises(ValueError):
            member_outputs(m, x)

    def test_greedy_and_ranking(self):
        # Member 0 gets every class right, member 1 gets none. Members 2/3
        # specialize. Verify greedy deletions by explicitly scoring each candidate.
        scores = torch.tensor([[[1., 0.], [0., 5.], [4., 0.], [0., 1.]],
                               [[0., 1.], [5., 0.], [1., 0.], [0., 4.]]])
        labels = torch.tensor([0, 1])
        paths = selections(scores, labels, 'mean', [7, 8])
        self.assertEqual(paths['accuracy'], [[0], [0, 2], [0, 2, 3], [0, 1, 2, 3]])
        self.assertEqual(paths['greedy'][-2], [0, 2, 3])
        self.assertEqual(paths['greedy'][-3], [2, 3])
        self.assertEqual(len(set(map(tuple, paths['exhaustive']))), 15)
        self.assertEqual(paths, selections(scores, labels, 'mean', [7, 8]))
        self.assertNotEqual(paths['random-7'], paths['random-8'])
        for agg in ('mean', 'sum'):
            path = selections(scores, labels, agg, [])['greedy']
            for subset, current in zip(path, path[1:]):
                def cost(keep):
                    logits = sum(scores[:, i] for i in keep)
                    return F.cross_entropy(logits/len(keep) if agg == 'mean' else logits, labels)
                candidates = itertools.combinations(current, len(subset))
                self.assertAlmostEqual(cost(subset).item(), min(map(cost, candidates)).item())

    def test_lut_codes(self):
        model = fixture()
        for ids in ([1], [0, 2]):
            report = check(slice_model(model, ids), torch.randn(32, 16))
            self.assertEqual(report['matched_codes'], 32*len(ids)*5)
            self.assertEqual(report['matched_neuron_cases'], 64)
