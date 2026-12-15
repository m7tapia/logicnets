import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

import study
from members import selections, tie_split_accuracy


class ProtocolTests(unittest.TestCase):
    def test_rebuild_development_roles(self):
        pool = np.random.RandomState(42).permutation(830000)[166000:]
        prefix = pool[np.random.RandomState(43).permutation(664000)[8192:8192+589824]]
        splits = study.indices()
        self.assertEqual(list(splits), ['train', 'checkpoint', 'pruning', 'explore'])
        self.assertEqual([len(a) for a in splits.values()], [524288, 32768, 16384, 16384])
        combined = np.concatenate(list(splits.values()))
        np.testing.assert_array_equal(combined, prefix)
        self.assertEqual(len(np.unique(combined)), len(prefix))
        reference = Path(__file__).resolve().parents[2]/'evidence/jsc-v3.json'
        self.assertEqual(study.manifest(splits), json.loads(reference.read_text()))
        smoke = study.active_rows(splits, True)
        np.testing.assert_array_equal(np.concatenate(list(smoke.values())), prefix[:5120])

    def test_prepare_and_tamper(self):
        with tempfile.TemporaryDirectory() as d, patch.object(study.baseline, 'read_jets') as reader:
            root = Path(d)/'new'
            study.prepare(root)
            reader.assert_not_called()
            self.assertEqual(len(json.loads((root/'plan.json').read_text())), 9)
            splits = study.load_indices(root)
            splits['pruning'][0] = splits['explore'][0]
            np.savez(root/'indices.npz', **splits)
            with self.assertRaisesRegex(ValueError, 'indices'):
                study.load_indices(root)
            (root/'manifest.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Manifest'):
                study.load_indices(root)

    def test_role_reader_and_scaling(self):
        schema = yaml.safe_load((study.baseline.HERE/'config/yaml_IP_OP_config.yml').read_text())
        header = ''.join(f'@ATTRIBUTE {name[2:]} numeric\n' for name in schema['Inputs'])
        header += '@ATTRIBUTE class {g,q,w,z,t}\n@DATA\n'
        lines = [f'{i},'*16 + 'gqwzt'[i % 5] for i in range(25)]
        lines[21] = 'bad,'*16 + 'bad'  # Fails if the reader parses this excluded row.
        roles = dict(train=np.arange(10)[::-1], checkpoint=np.arange(10, 15),
                     pruning=np.arange(15, 20)[::-1], explore=np.arange(20, 25))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'fixture.arff'
            path.write_text(header + '\n'.join(lines))
            with patch.object(study.baseline, 'DATA', path), patch.object(
                    study.baseline, 'MD5', hashlib.md5(path.read_bytes()).hexdigest()):
                train, val = study.partitions(roles, 'checkpoint')
                prune = study.partitions(roles, 'pruning')
                for data, role in [(train, 'train'), (val, 'checkpoint'), (prune, 'pruning')]:
                    np.testing.assert_array_equal(data[2], roles[role])
                    np.testing.assert_array_equal(data[1], roles[role] % 5)
                    expected = (roles[role]-4.5)/np.std(roles['train'])
                    np.testing.assert_allclose(data[0][:, 0], expected, atol=1e-6)
                with self.assertRaises(ValueError):
                    study.partitions(roles, 'final')
                with self.assertRaisesRegex(ValueError, 'checkpoint rows'):
                    study.train_run(None, study.configuration(4, 1101), roles, train, prune)

    def test_matched_cost_and_config(self):
        self.assertEqual(study.PRIMARY, {4: 2, 8: 4, 16: 4})
        for seed in study.SEEDS:
            plans = []
            for n in study.SIZES:
                c = study.configuration(n, seed)
                self.assertEqual(study.costs(c, c['limit']), dict(
                    train_examples=52428800, updates=51200, member_examples=n*52428800))
                self.assertEqual(c.pop('ensemble_size'), n)
                self.assertEqual(c.pop('primary_retained'), study.PRIMARY[n])
                c.pop('source')
                plans.append(c)
            self.assertTrue(all(c == plans[0] for c in plans))
        with self.assertRaises(ValueError):
            study.configuration(4, 8766)

    def test_tie_credit_and_permutation(self):
        scores = torch.tensor([[2, 0, 0, 0, 0], [2, 2, 1, 1, 1], [0, 1, 1, 1, 0],
                               [1, 1, 1, 0, 1], [0, 0, 0, 0, 0]])
        y = torch.arange(5)
        expected = (1 + 1/2 + 1/3 + 0 + 1/5)/5
        self.assertAlmostEqual(tie_split_accuracy(scores, y).item(), expected)
        self.assertAlmostEqual(tie_split_accuracy(scores.flip(1), 4-y).item(), expected)
        # Class zero would favor the always-tied member under first-index argmax.
        a = torch.zeros(5, 5)
        b = torch.eye(5)
        b[1, 0] = 2
        y = torch.zeros(5, dtype=torch.long)
        self.assertEqual(selections(torch.stack([a, b], 1), y, 'mean', [])['accuracy'][0], [1])

    def test_checkpoint_uses_first_tie_split_maximum(self):
        c = dict(study.configuration(4, 1101), epochs=3, batch_size=16)
        data = torch.randn(16, 16), torch.arange(16) % 5, None
        # The first-index rule prefers epoch 1. Equal fractional scores favor epoch 2.
        results = [(dict(correct=h, tie_split_accuracy_pct=t), None)
                   for h, t in [(12, 40.), (8, 55.), (9, 55.)]]
        with tempfile.TemporaryDirectory() as d, patch.object(
                study.baseline, 'evaluate', side_effect=results):
            study.baseline.fit(c, data, data, Path(d))
            saved = torch.load(Path(d)/'best.pt', map_location='cpu', weights_only=True)
            self.assertEqual(saved['epoch'], 2)

    def test_decision_metrics(self):
        y = torch.arange(5)
        codes = torch.eye(5)
        codes[0, 1] = 1
        scores = codes.clone()
        scores[0, 1] += 1e-6
        m = study.measure(scores, codes, y)
        self.assertEqual((m['correct'], m['code_correct'], m['code_ties'],
                          m['code_argmax_changes']), (4, 5, 1, 1))
        self.assertEqual(m['tie_split_accuracy_pct'], 90.)
        self.assertEqual(m['recall'], [0., 1., 1., 1., 1.])
        with self.assertRaisesRegex(ValueError, 'Non-tied'):
            study.measure(scores, torch.eye(5), y)

    def test_exhaustive_comparisons_and_frozen_reference(self):
        for n, k, count in ((4, 2, 6), (8, 4, 70), (16, 4, 1820)):
            paths = selections(torch.zeros(5, n, 5), torch.arange(5), 'mean', study.RANDOM_SEEDS, k)
            sets = [s for s in paths['exhaustive'] if len(s) == k]
            self.assertEqual(sets, list(map(list, itertools.combinations(range(n), k))))
            values = {study.subset_key(s): dict(loss=i, tie_split_accuracy_pct=50.)
                      for i, s in enumerate(sets)}
            first = study.compare_primary(paths, values, k)
            self.assertEqual(first['count'], count)
            self.assertEqual(first['pruning_min_loss_ids'], sets[0])
            self.assertEqual(first['comparisons']['uniform_exact']['loss'], (count-1)/2)
            self.assertEqual(first['comparisons']['greedy']['loss_minus_reference'], count-1)
            values[study.subset_key(sets[-1])]['loss'] = -1
            frozen = study.compare_primary(paths, values, k, first['pruning_min_loss_ids'])
            self.assertEqual(frozen['comparisons']['greedy']['loss_minus_reference'], -1)

    def test_synthetic_pipeline_and_cache(self):
        # Exercise restoration on a disposable 32-row fixture.
        splits = dict(train=np.arange(32), checkpoint=np.arange(32, 47),
                      pruning=np.arange(47, 62), explore=np.arange(62, 77))
        x = np.random.default_rng(4).standard_normal((77, 16)).astype('float32')
        y = np.arange(77) % 5
        seen = []

        def synthetic(path, rows):
            seen.append(rows.copy())
            return x[rows], y[rows], rows

        with tempfile.TemporaryDirectory() as d, patch.object(study.baseline, 'read_jets', synthetic):
            out = Path(d)/'fixture'
            c = dict(study.configuration(8, 1101), epochs=2, batch_size=16, limit=32)
            study.train_run(out, c, splits, *study.partitions(splits, 'checkpoint'))
            with self.assertRaisesRegex(ValueError, 'Freeze'):
                study.analyze(out, c, splits, 'explore')
            self.assertEqual(len(seen), 1)
            a = study.analyze(out, c, splits, 'pruning')
            self.assertFalse((out/'explore-members.npz').exists())
            with patch.object(study, 'selections', side_effect=AssertionError('Re-selected')):
                b = study.analyze(out, c, splits, 'explore')
            self.assertEqual(a['paths'], b['paths'])
            self.assertEqual(a['primary']['pruning_min_loss_ids'], b['primary']['pruning_min_loss_ids'])
            self.assertEqual(len(seen), 3)
            for rows, role in zip(seen, ('checkpoint', 'pruning', 'explore')):
                np.testing.assert_array_equal(rows, np.r_[splits['train'], splits[role]])
            with patch.object(study.baseline, 'build', side_effect=AssertionError('Rebuilt model')):
                self.assertEqual(study.analyze(out, c, splits, 'pruning'), a)
                self.assertEqual(study.analyze(out, c, splits, 'explore'), b)
            self.assertEqual(len(seen), 3)
            path = out/'explore-members.npz'
            with np.load(path) as cache:
                raw = dict(cache)
            raw['scores'][0, 0, 0] += 1
            np.savez(path, **raw)
            with self.assertRaisesRegex(ValueError, 'Corrupt'):
                study.analyze(out, c, splits, 'explore')
            path.write_bytes((out/'pruning-members.npz').read_bytes())
            with self.assertRaisesRegex(ValueError, 'metadata'):
                study.analyze(out, c, splits, 'explore')
            (out/'selection.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Frozen'):
                study.analyze(out, c, splits, 'explore')
