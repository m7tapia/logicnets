import json
import os
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace

import numpy as np
from pathlib import Path

import torch
import yaml

import baseline as run
from ensemble import AveragingJetNeqModel


# These tests parse every OpenML row, including the 166,000 pilot-test rows (no model is
# scored on them). They run only on request: LOGICNETS_READ_ALL_ROWS=1.
FULL_READ = unittest.skipUnless(run.DATA.exists() and os.environ.get('LOGICNETS_READ_ALL_ROWS') == '1',
                                'set LOGICNETS_READ_ALL_ROWS=1 with the OpenML file to parse all rows')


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

    def test_paper_variant(self):
        c = run.config(Namespace(mnist=False, members=4, epochs=2, member_bits=2,
                                 aggregation='mean', seed=None, limit=128))
        self.assertEqual(c['seed'], 8766)
        a = run.build(c).train()
        b = run.build(dict(c)).train()
        expected = a(self.x)/4
        self.assertGreater(expected.std().item(), 0)
        torch.testing.assert_close(run.logits(b, self.x), expected, rtol=0, atol=0)
        for net in a.ensemble[1:-1]:
            self.assertEqual(int(net.module_list[-1].output_quant.get_scale_factor_bits()[1]), 2)
        b.model_config['aggregation'] = 'sum'
        torch.testing.assert_close(run.logits(b, self.x), expected*4)
        labels = torch.arange(len(self.x)) % 5
        self.assertNotEqual(torch.nn.functional.cross_entropy(expected, labels).item(),
                            torch.nn.functional.cross_entropy(expected*4, labels).item())

    def test_manual_accuracy_and_mode(self):
        m = torch.nn.Identity()
        m.model_config = {'aggregation': 'sum'}
        m.shared_input_layer = m.shared_output_layer = True
        scores = torch.tensor([[1., 0.], [0., 3.], [1., 1.], [-1., 0.]])
        metrics, pred = run.evaluate(m, (scores, torch.tensor([0, 0, 0, 1]), None))
        self.assertFalse(m.training)
        self.assertEqual(metrics['accuracy'], 75)
        self.assertEqual(pred.tolist(), [0, 1, 0, 1])

    def test_original_forward_matches_batched_projection(self):
        # Verbatim body of SparseLinearNeq.forward at upstream 3eaeb444, including the imask
        # gather and quantizers, so the comparison covers the code that produced archived results.
        def original(self, x):
            if self.apply_input_quant:
                x = self.input_quant(x)
            if self.input_post_transform is not None:
                x = self.input_post_transform(x)
            x = x[:, self.imask]
            x = x.repeat(1,1,self.width_n).reshape(x.size(0), x.size(1)*self.width_n, self.fan_in)
            residual0 = self.res0(x)
            x = self.fc1(x)
            x = self.relu(x)
            x = x.reshape(x.size(0), int(x.size(1)/self.width_n), self.width_n)
            x = x.repeat(1,1,self.width_n).reshape(x.size(0), x.size(1)*self.width_n, self.width_n)
            x = self.fc2(x)
            x = x + residual0
            x = self.relu(x)
            x = x.reshape(x.size(0), int(x.size(1)/self.width_n), self.width_n)
            residual1 = self.res1(x)
            x = x.repeat(1,1,self.width_n).reshape(x.size(0), x.size(1)*self.width_n, self.width_n)
            x = self.fc3(x)
            x = self.relu(x)
            x = x.reshape(x.size(0), int(x.size(1)/self.width_n), self.width_n)
            x = self.fc4(x)
            x = x + residual1
            if self.output_pre_transform is not None:
                x = self.output_pre_transform(x)
            if self.apply_output_quant:
                x = self.output_quant(x)
            return x

        net = self.model.ensemble[1].double().eval()
        first, last = net.module_list
        # Unquantized core: exact agreement of values and every parameter gradient.
        for layer, width in ((first, 16), (last, 64)):
            layer.apply_input_quant = layer.apply_output_quant = False
            x = torch.randn(33, width, dtype=torch.double, requires_grad=True)
            new, old = layer(x), original(layer, x)
            torch.testing.assert_close(new, old, rtol=1e-12, atol=1e-12)
            params = [x] + [p for name, p in layer.named_parameters() if name.startswith(('fc', 'res'))]
            weights = torch.randn_like(new)
            for a, b in zip(torch.autograd.grad(new, params, weights),
                            torch.autograd.grad(old, params, weights)):
                torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        # With quantizers on, float64 codes must agree exactly.
        first.apply_input_quant = first.apply_output_quant = True
        x = torch.randn(256, 16, dtype=torch.double)
        torch.testing.assert_close(first(x), original(first, x), rtol=0, atol=0)

    def test_aggregation_requires_hybrid_sum(self):
        c = dict(self.config, shared_input_layer=False, shared_output_layer=False,
                 aggregation='mean')
        plain = AveragingJetNeqModel(c, 4)  # forward already averages members
        with self.assertRaisesRegex(ValueError, 'hybrid'):
            run.logits(plain, self.x)

    def test_validation_selection_and_strict_reload(self):
        c = run.config(Namespace(mnist=False, members=4, epochs=3, member_bits=2,
                                 aggregation='mean', seed=7, limit=96))
        c['batch_size'] = 32
        labels = torch.arange(128) % 5
        train = self.x[:96], labels[:96], None
        val = self.x[96:], labels[96:], None
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            run.fit(c, train, val, path)  # no test set available to fit
            rows = [json.loads(s) for s in (path/'epochs.jsonl').read_text().splitlines()]
            first = max(rows, key=lambda row: row['validation']['correct'])
            model, epoch, metrics = run.restore(path, json.loads(json.dumps(c)), val)
            self.assertEqual(epoch, first['epoch'])
            self.assertEqual(metrics, first['validation'])
            self.assertFalse(model.training)
            restored, _, _ = run.restore(path, c, val)
            torch.testing.assert_close(model(self.x), restored(self.x), rtol=0, atol=0)
            with self.assertRaises(ValueError):
                run.restore(path, dict(c, seed=5), val)


class DataTests(unittest.TestCase):
    def test_split_and_scaling(self):
        x = np.random.default_rng(17).normal(size=(100, 16)).astype('float32')
        ids = np.arange(100)
        train, val, test = run.split_jets(x, ids % 5, ids, 0, valid=10)
        self.assertEqual([len(d[2]) for d in (train, val, test)], [70, 10, 20])
        np.testing.assert_array_equal(np.sort(np.concatenate([d[2] for d in (train, val, test)])), ids)
        raw = x[train[2]]
        np.testing.assert_allclose(val[0], (x[val[2]]-raw.mean(0))/raw.std(0), atol=1e-6)
        x[np.r_[val[2], test[2]]] += 1000
        again = run.split_jets(x, ids % 5, ids, 0, valid=10)
        torch.testing.assert_close(again[0][0], train[0], rtol=0, atol=0)
        for a, b in zip(again, [train, val, test]):
            np.testing.assert_array_equal(a[2], b[2])
            np.testing.assert_array_equal(a[1], b[2] % 5)

    @FULL_READ
    def test_real_input_and_splits(self):
        x, y, ids = run.read_jets(run.DATA)
        self.assertEqual(x.shape, (830000, 16))
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(y.dtype, np.int64)
        self.assertEqual(set(y), set(range(5)))
        train, val, test = run.split_jets(x, y, ids, 32768)
        self.assertEqual([len(d[2]) for d in (train, val, test)], [32768, 8192, 166000])
        self.assertEqual(len(np.unique(np.concatenate([d[2] for d in (train, val, test)]))),
                         32768+8192+166000)
        torch.testing.assert_close(train[0].mean(0), torch.zeros(16), atol=1e-6, rtol=0)

    def test_compact_training_prefix_stays_inside_v3_training_role(self):
        import study
        n = 830000  # OpenML 42468 has no duplicate vectors, so positions equal row IDs
        x = np.zeros((n, 16), dtype='float32')
        x[:, 0] = np.arange(n) % 7  # nonzero variance for the scaler
        train, _, _ = run.split_jets(x, np.arange(n) % 5, np.arange(n), run.V3_TRAIN_ROWS)
        np.testing.assert_array_equal(train[2], study.indices()['train'])

    def test_cli_refuses_v3_held_out_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            for limit in ('0', str(run.V3_TRAIN_ROWS + 1)):
                result = subprocess.run([sys.executable, run.__file__, str(Path(tmp)/limit),
                                         '--limit', limit], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('--allow-v3-rows', result.stderr)
                self.assertFalse((Path(tmp)/limit).exists())

    def test_library_must_come_from_this_checkout(self):
        import logicnets
        from unittest.mock import patch
        run.check_sources()  # the suite runs with PYTHONPATH=src
        with patch.object(logicnets, '__file__', '/elsewhere/src/logicnets/__init__.py'):
            with self.assertRaisesRegex(ImportError, 'PYTHONPATH'):
                run.check_sources()

    def test_mnist(self):
        train, val, test = run.split_mnist(0)
        self.assertEqual([d[0].shape for d in (train, val, test)],
                         [(55000, 784), (5000, 784), (10000, 784)])
        ids = np.concatenate([d[2] for d in (train, val, test)])
        np.testing.assert_array_equal(np.sort(ids), np.arange(70000))
        self.assertEqual(set(train[1].tolist()), set(range(10)))
        self.assertAlmostEqual(train[0].min().item(), -.1307/.3081, places=6)
        self.assertAlmostEqual(train[0].max().item(), .8693/.3081, places=6)
        c = run.config(Namespace(mnist=True, members=4, epochs=5, member_bits=2,
                                 aggregation='mean', seed=None, limit=0))
        m = run.build(c).train()
        self.assertEqual(len(m.ensemble[1:-1]), 4)
        for net in m.ensemble[1:-1]:
            self.assertEqual(net.num_neurons, [784, 600, 300, 300, 10])
            for layer in net.module_list:
                self.assertEqual((layer.width_n, layer.fan_in), (16, 4))
                self.assertEqual(int(layer.output_quant.get_scale_factor_bits()[1]), 2)
        y = run.logits(m, train[0][:64])
        self.assertEqual(y.shape, (64, 10))
        torch.nn.functional.cross_entropy(y, train[1][:64]).backward()
        for net in m.ensemble[1:-1]:
            grad = net.module_list[0].fc1.weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_larger_jets(self):
        for count, bits in [(16, 2), (32, 4)]:
            c = run.config(Namespace(mnist=False, members=count, epochs=10, member_bits=2,
                                     aggregation='mean', seed=None, limit=32768))
            model = run.build(c)
            members = model.ensemble[1:-1]
            self.assertEqual(len(members), count)
            for net in members:
                self.assertEqual(net.num_neurons, [16, 64, 5])
                self.assertEqual(int(net.module_list[0].input_quant.get_scale_factor_bits()[1]), bits)
            x = torch.randn(64, 16)
            out = run.logits(model, x)
            self.assertEqual(out.shape, (64, 5))
            torch.nn.functional.cross_entropy(out, torch.arange(64) % 5).backward()
            for net in members:
                self.assertGreater(net.module_list[-1].fc4.weight.grad.abs().sum().item(), 0)


    @FULL_READ
    def test_validation_only_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'integration'
            cmd = [sys.executable, run.__file__, str(out), '--epochs', '2', '--limit', '2048']
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            record = json.loads((out/'run.json').read_text())
            self.assertEqual(record['status'], 'complete')
            self.assertEqual(len(record['commit']), 40)
            self.assertEqual(record['config']['seed'], 8766)
            self.assertEqual(record['splits']['train']['n'], 2048)
            self.assertIn('torch', record['packages'])
            self.assertIn('dirty', record)
            self.assertNotIn('test', record)
            self.assertFalse((out/'predictions.npz').exists())
            self.assertTrue((out/record['checkpoint']).exists())
            subprocess.run([sys.executable, run.__file__, str(out), '--replay'],
                           check=True, stdout=subprocess.DEVNULL)
