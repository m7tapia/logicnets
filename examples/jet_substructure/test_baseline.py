import unittest
from pathlib import Path

import torch
import yaml

from ensemble import AveragingJetNeqModel


class NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8766)
        path = Path(__file__).parent / 'averaging_small_final/averaging_small_ensemble_size4/hparams.yml'
        self.config = dict(yaml.safe_load(path.read_text()), gpu=False)
        self.model = AveragingJetNeqModel(self.config, 4)
        self.x = torch.randn(128, 16)

    def test_projection_matches_legacy_outputs_and_gradients(self):
        # forward_to_fill_luts retains the original repeat/multiply/reduce implementation.
        layer = self.model.ensemble[1].module_list[0].double()
        layer.apply_input_quant = layer.apply_output_quant = False
        layer.imask.data[:] = torch.tensor([0, 1, 2])
        x = torch.randn(7, 3, dtype=torch.double, requires_grad=True)
        y = layer(x)
        reference = layer.forward_to_fill_luts(x)
        torch.testing.assert_close(y, reference)
        params = [x] + [p for name, p in layer.named_parameters()
                        if name.startswith(('fc', 'res'))]
        weights = torch.randn_like(y)
        for a, b in zip(torch.autograd.grad(y, params, weights),
                        torch.autograd.grad(reference, params, weights)):
            torch.testing.assert_close(a, b)

    def test_hybrid(self):
        m = self.model.eval()
        members = m.ensemble[1:-1]
        self.assertEqual(len(members), 4)
        self.assertEqual(len({id(net.module_list[0].input_quant) for net in members}), 4)
        self.assertFalse(torch.equal(members[0].module_list[0].fc1.weight,
                                     members[1].module_list[0].fc1.weight))
        bits = lambda q: int(q.get_scale_factor_bits()[1])
        self.assertEqual(bits(m.input_quant), 6)
        self.assertEqual(bits(m.output_quant_layer.output_quant), 2)
        torch.testing.assert_close(m.output_quant_layer.fc.mask(), torch.eye(20))
        for block in m.input_quant_layer.fc.mask().split(16):
            torch.testing.assert_close(block.sum(0), torch.ones(16))
            torch.testing.assert_close(block.sum(1), torch.ones(16))
        parts = []
        for net, data in zip(members, m.input_quant_layer(self.x).split(16, dim=1)):
            a, b = net.module_list
            self.assertEqual((a.in_features, a.out_features, b.in_features, b.out_features),
                             (16, 64, 64, 5))
            self.assertEqual((bits(a.input_quant), bits(a.output_quant), bits(b.output_quant)),
                             (2, 2, 3))  # archived hybrid override
            self.assertIs(a.output_quant, b.input_quant)
            for layer in (a, b):
                self.assertEqual((layer.width_n, layer.imask.shape[1]), (16, 3))
                self.assertFalse(layer.imask.requires_grad)
                self.assertTrue((layer.imask.diff() > 0).all())
            parts.append(net(data))
        quantized = m.output_quant_layer(torch.cat(parts, 1))
        expected = sum(quantized.split(5, dim=1))
        self.assertEqual(expected.shape, (128, 5))
        torch.testing.assert_close(m(self.x), expected)

    def test_joint_training(self):
        model = self.model.train()
        opt = torch.optim.AdamW(model.parameters(), weight_decay=0)
        loss = torch.nn.functional.cross_entropy(model(self.x)/4, torch.arange(128) % 5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        params = [net.module_list[1].fc4.weight for net in model.ensemble[1:-1]]
        params += [model.input_quant_layer.fc.weight, model.output_quant_layer.fc.weight]
        before = [p.detach().clone() for p in params]
        opt.step()
        for p, old in zip(params, before):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
            self.assertFalse(torch.equal(p, old))
