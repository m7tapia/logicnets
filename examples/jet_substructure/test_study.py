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

import baseline
import study
from members import member_outputs, selections, tie_split_accuracy

# The jsc-v3 study as it ran before recipes existed: OpenML, mean, 2-bit members.
V3 = dict(study.PRIMARY_RECIPE, dataset='openml', aggregation='mean', member_bits=2, sizes=[4, 8, 16])
PRIMARY = study.PRIMARY_RECIPE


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
            study.prepare(root, V3)
            reader.assert_not_called()
            self.assertEqual(len(json.loads((root/'plan.json').read_text())), 9)
            self.assertEqual(study.load_recipe(root), V3)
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
        self.assertEqual(study.PRIMARY, {1: 1, 4: 2, 8: 4, 16: 4})
        for recipe, rows, updates in ((V3, 524288, 51200), (PRIMARY, 625604, 61100)):
            for seed in study.SEEDS:
                plans = []
                for n in recipe['sizes']:
                    c = study.configuration(n, seed, recipe=recipe)
                    self.assertEqual(study.costs(c, c['limit']), dict(
                        train_examples=rows*100, updates=updates, member_examples=n*rows*100))
                    self.assertEqual(c.pop('ensemble_size'), n)
                    self.assertEqual(c.pop('primary_retained'), study.PRIMARY[n])
                    plans.append(c)
                self.assertTrue(all(c == plans[0] for c in plans))
        with self.assertRaises(ValueError):
            study.configuration(4, 8766)
        with self.assertRaises(ValueError):
            study.configuration(1, 1101, recipe=V3)

    def test_primary_recipe(self):
        c = study.configuration(4, 1101)
        self.assertEqual((c['dataset'], c['aggregation'], c['shared_output_bitwidth'], c['output_bitwidth'],
                          c['input_bitwidth'], c['hidden_layers'], c['epochs']),
                         ('cernbox', 'sum', 3, 2, 2, [64], 100))
        for bad in (dict(dataset='mnist'), dict(aggregation='max'), dict(member_bits=4), dict(epochs=0),
                    dict(sizes=[2]), dict(sizes=[8, 4]), dict(seeds=[1101, 1101]), dict(snapshot_every=-1),
                    dict(extra=1)):
            with self.assertRaises(ValueError, msg=bad):
                study.check_recipe(dict(PRIMARY, **bad))

    def test_member_precision_and_aggregation(self):
        """Training, inference and subset scores agree for both recipes."""
        x = torch.randn(256, 16)
        for agg, bits in (('sum', 3), ('mean', 2)):
            model = baseline.build(study.configuration(4, 1101, recipe=dict(
                PRIMARY, aggregation=agg, member_bits=bits))).eval()
            quant = model.ensemble[1].module_list[-1].output_quant
            self.assertEqual(int(quant.get_scale_factor_bits()[1]), bits)
            self.assertEqual(int(model.output_quant_layer.output_quant.get_scale_factor_bits()[1]), 2)
            scores = member_outputs(model, x)
            total = scores.sum(1)
            torch.testing.assert_close(model(x), total, rtol=0, atol=0)
            expected = total if agg == 'sum' else total / 4
            torch.testing.assert_close(baseline.logits(model, x), expected, rtol=0, atol=0)

    def test_sizes_share_member_initialization(self):
        models = {n: baseline.build(study.configuration(n, 1101)) for n in study.SIZES}
        for n, model in models.items():
            for i in range(min(n, 4)):
                for a, b in zip(model.ensemble[i+1].state_dict().values(),
                                models[4].ensemble[i+1].state_dict().values()):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_cernbox_roles_exclude_final_test_and_reserve(self):
        from sklearn.model_selection import train_test_split
        roles, test = study.cernbox_roles()
        _, expected = train_test_split(np.arange(986806), test_size=.2, random_state=42)
        np.testing.assert_array_equal(test, expected)
        self.assertEqual(len(test), 197362)
        self.assertEqual({k: len(v) for k, v in roles.items()},
                         dict(train=625604, checkpoint=32768, pruning=32768, explore=32768, reserve=65536))
        combined = np.concatenate([*roles.values(), test])
        self.assertEqual(len(np.unique(combined)), 986806)
        splits = study.indices('cernbox')
        self.assertEqual(list(splits), ['train', 'checkpoint', 'pruning', 'explore'])
        reference = Path(__file__).resolve().parents[2]/'evidence/jsc-cernbox-v1.json'
        self.assertEqual(study.manifest(splits, 'cernbox'), json.loads(reference.read_text()))
        for leaked in (test[:1], roles['reserve'][:1]):
            bad = dict(splits, pruning=np.r_[splits['pruning'][:3], leaked])
            with patch.object(study.baseline, 'read_cernbox', side_effect=AssertionError('read')):
                with self.assertRaisesRegex(ValueError, 'Final test or reserve'):
                    study.partitions(bad, 'pruning', 'cernbox')

    @unittest.skipUnless(study.baseline.CERNBOX.exists(), 'CERNBox file not downloaded')
    def test_cernbox_reader(self):
        rows = study.indices('cernbox')['checkpoint'][:50]
        x, y, ids = study.baseline.read_cernbox(study.baseline.CERNBOX, rows)
        np.testing.assert_array_equal(ids, rows)
        self.assertEqual((x.shape, x.dtype, y.dtype), ((50, 16), np.float32, np.int64))
        x2, y2, _ = study.baseline.read_cernbox(study.baseline.CERNBOX, rows[::-1])
        np.testing.assert_array_equal(x2, x[::-1])
        np.testing.assert_array_equal(y2, y[::-1])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            study.baseline.read_cernbox(study.baseline.CERNBOX, np.r_[rows, rows[:1]])

    def test_cernbox_reader_rejects_other_files(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'other.h5'
            path.write_bytes(b'not the file')
            with self.assertRaisesRegex(ValueError, 'CERNBox'):
                study.baseline.read_cernbox(path, np.arange(3))

    def test_budget_snapshots_match_shorter_runs(self):
        data = torch.randn(48, 16), torch.arange(48) % 5, None
        c = dict(study.configuration(4, 1101), batch_size=16)
        with tempfile.TemporaryDirectory() as d:
            long, short = Path(d)/'long', Path(d)/'short'
            long.mkdir()
            short.mkdir()
            study.baseline.fit(dict(c, epochs=4, snapshot_every=2), data, data, long)
            study.baseline.fit(dict(c, epochs=2, snapshot_every=0), data, data, short)
            self.assertEqual(sorted(p.name for p in long.glob('best-e*')), ['best-e0002.pt', 'best-e0004.pt'])
            self.assertEqual(list(short.glob('best-e*')), [])
            a = torch.load(long/'best-e0002.pt', weights_only=True)
            b = torch.load(short/'best.pt', weights_only=True)
            self.assertEqual(a['epoch'], b['epoch'])
            for k in b['weights']:
                torch.testing.assert_close(a['weights'][k], b['weights'][k], rtol=0, atol=0)
            rows = [json.loads(r) for r in (long/'epochs.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['lr_start'], c['learning_rate'])
            self.assertTrue(all(r['lr_end'] < r['lr_start'] for r in rows))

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
        for recipe in (V3, dict(V3, aggregation='sum', member_bits=3, sizes=[1, 4, 8, 16])):
            with self.subTest(aggregation=recipe['aggregation']):
                self.synthetic_pipeline(recipe)

    def synthetic_pipeline(self, recipe):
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
            c = dict(study.configuration(8, 1101, recipe=recipe), epochs=2, batch_size=16, limit=32)
            study.train_run(out, c, splits, *study.partitions(splits, 'checkpoint'))
            other = dict(c, aggregation='mean' if c['aggregation'] == 'sum' else 'sum')
            with self.assertRaisesRegex(ValueError, 'protocol mismatch'):
                study.analyze(out, other, splits, 'pruning')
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
