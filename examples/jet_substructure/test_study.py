import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import study


class ProtocolTests(unittest.TestCase):
    def test_rebuild_historical_exclusions_and_roles(self):
        raw = np.random.RandomState(42).permutation(830000)
        old = raw[166000:][np.random.RandomState(43).permutation(664000)]
        splits = study.indices()
        self.assertEqual([len(splits[k]) for k in ('train', 'checkpoint', 'pruning', 'final')],
                         [524288, 32768, 32768, 65984])
        combined = np.concatenate(list(splits.values()))
        np.testing.assert_array_equal(combined, old[8192:])
        self.assertEqual(len(np.unique(np.r_[raw[:166000], old[:8192], combined])), 830000)
        reference = Path(__file__).resolve().parents[2]/'evidence/jsc-v2.json'
        self.assertEqual(study.manifest(splits), json.loads(reference.read_text()))

    def test_split_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            splits = study.indices()
            study.baseline.dump(root/'manifest.json', study.manifest(splits))
            np.savez(root/'indices.npz', **splits)
            study.load_indices(root)
            splits['pruning'][0] = splits['final'][0]
            np.savez(root/'indices.npz', **splits)
            with self.assertRaisesRegex(ValueError, 'indices'):
                study.load_indices(root)
            (root/'manifest.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Manifest'):
                study.load_indices(root)

    def test_access_and_scaling(self):
        # Deliberately out-of-bounds IDs fail on forbidden reads.
        x = np.arange(10000, dtype=np.float32).reshape(-1, 2)
        y = np.arange(len(x)) % 5
        roles = dict(train=np.arange(4096), checkpoint=np.arange(4096, 4120),
                     pruning=np.array([7000]), final=np.array([8000]))
        train, val = study.partitions(x, y, roles, False, False)
        roles['pruning'] = np.arange(4120, 4150)
        again, pruning = study.partitions(x, y, roles, False, True)
        raw = x[roles['train']].astype(float)
        for data, role in ((train, 'train'), (val, 'checkpoint'), (again, 'checkpoint'),
                           (pruning, 'pruning')):
            np.testing.assert_array_equal(data[2], roles[role])
            np.testing.assert_allclose(data[0], (x[data[2]]-raw.mean(0))/raw.std(0), atol=1e-6)
        with self.assertRaisesRegex(ValueError, 'selection rows'):
            study.select_run(None, study.configuration(4, 1101), roles, val, train)
        with self.assertRaisesRegex(ValueError, 'checkpoint rows'):
            study.train_run(None, study.configuration(4, 1101), roles, train, pruning)
        a, b = study.partitions(x, y, roles, True, False)
        c, d = study.partitions(x, y, roles, True, True)
        np.testing.assert_array_equal(b[2], c[2])
        np.testing.assert_array_equal(np.r_[a[2], b[2], d[2]], roles['train'])

    def test_paired_cost_and_config(self):
        for seed in study.SEEDS:
            plans = []
            for n in study.SIZES:
                c = study.configuration(n, seed)
                self.assertEqual(study.costs(c, c['limit']), dict(
                    train_examples=52428800, updates=51200, member_examples=n*52428800))
                self.assertEqual(c.pop('ensemble_size'), n)
                c.pop('source')
                plans.append(c)
            self.assertEqual(*plans)
        with self.assertRaises(ValueError):
            study.configuration(4, 8766)

    def test_decision_metrics(self):
        y = torch.arange(5)
        codes = torch.eye(5)
        codes[0, 1] = 1
        scores = codes.clone()
        scores[0, 1] += 1e-6
        m = study.measure(scores, codes, y)
        self.assertEqual((m['correct'], m['code_correct'], m['code_ties'],
                          m['code_argmax_changes']), (4, 5, 1, 1))
        self.assertEqual(m['recall'], [0., 1., 1., 1., 1.])
        with self.assertRaisesRegex(ValueError, 'Non-tied'):
            study.measure(scores, torch.eye(5), y)
