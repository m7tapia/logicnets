"""The independent smoke verifier must agree with study.py and catch protocol drift."""
import hashlib
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import study

SPEC = importlib.util.spec_from_file_location(
    'verify_smoke', Path(__file__).resolve().parents[2] / 'evidence/verify_smoke.py')
verify_smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify_smoke)


V3 = dict(study.PRIMARY_RECIPE, dataset='openml', aggregation='mean', member_bits=2, sizes=[4, 8, 16])


class VerifierTests(unittest.TestCase):
    recipe = V3
    sizes = (4,)

    @classmethod
    def setUpClass(cls):
        # Synthetic, learnable rows keyed by the real smoke IDs. No dataset access.
        dataset = cls.recipe['dataset']
        ids = np.concatenate(list(study.active_rows(study.indices(dataset), True).values()))
        x = np.random.default_rng(5).standard_normal((len(ids), 16)).astype('float32')
        y = x[:, :5].argmax(1).astype('int64')
        cls.lookup = {int(i): k for k, i in enumerate(ids)}
        cls.x, cls.y = x, y
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / 'root'
        with patch.object(study.baseline, 'read_jets', cls.read_jets), \
                patch.object(study.baseline, 'read_cernbox', cls.read_jets):
            study.prepare(cls.root, cls.recipe)
            splits = study.load_indices(cls.root, dataset)
            for n in cls.sizes:
                c = study.configuration(n, 1101, smoke=True, recipe=cls.recipe)
                out = cls.root / f'smoke-xs{n}-1101'
                data = study.partitions(study.active_rows(splits, True), 'checkpoint', dataset)
                study.train_run(out, c, splits, *data)
                study.analyze(out, c, splits, 'pruning')
                study.analyze(out, c, splits, 'explore')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def read_jets(cls, path, rows):
        k = [cls.lookup[int(i)] for i in rows]
        return cls.x[k], cls.y[k], rows

    def reader(self, ids):
        x, y, _ = self.read_jets(None, ids)
        return x, y

    def test_agrees_with_study(self):
        self.assertEqual(verify_smoke.main(self.root, reader=self.reader), ['smoke-xs4-1101'])

    def test_rejects_altered_selection_with_forged_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'copy'
            shutil.copytree(self.root, root)
            out = root / 'smoke-xs4-1101'
            report = json.loads((out / 'selection.json').read_text())
            report['paths']['greedy'][0] = [3] if report['paths']['greedy'][0] != [3] else [0]
            (out / 'selection.json').write_text(json.dumps(report))
            digest = hashlib.sha256((out / 'selection.json').read_bytes()).hexdigest()
            (out / 'selection.sha256').write_text(digest + '\n')
            explore = json.loads((out / 'exploration.json').read_text())
            explore['selection_sha256'] = digest
            (out / 'exploration.json').write_text(json.dumps(explore))
            with self.assertRaisesRegex(AssertionError, 'paths differ'):
                verify_smoke.main(root, reader=self.reader)

    def test_rejects_v2_layout(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'v2'
            root.mkdir()
            for name in ('manifest.json', 'recipe.json'):
                shutil.copy(self.root / name, root / name)
            with np.load(self.root / 'indices.npz') as saved:
                splits = dict(saved)
            splits['final'] = splits.pop('explore')
            np.savez(root / 'indices.npz', **splits)
            with self.assertRaisesRegex(AssertionError, 'four v3 roles'):
                verify_smoke.main(root, reader=self.reader)


class CernboxVerifierTests(unittest.TestCase):
    """Primary recipe: CERNBox roles, summed members, 3-bit member outputs, size 1."""
    recipe = dict(study.PRIMARY_RECIPE, snapshot_every=100)
    sizes = (1, 4)
    setUpClass = VerifierTests.__dict__['setUpClass']
    tearDownClass = VerifierTests.__dict__['tearDownClass']
    read_jets = VerifierTests.__dict__['read_jets']
    reader = VerifierTests.reader

    def test_agrees_with_study(self):
        self.assertEqual(verify_smoke.main(self.root, reader=self.reader), ['smoke-xs1-1101', 'smoke-xs4-1101'])

    def test_rejects_recipe_drift(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'copy'
            shutil.copytree(self.root, root)
            recipe = json.loads((root / 'recipe.json').read_text())
            recipe['aggregation'] = 'mean'
            (root / 'recipe.json').write_text(json.dumps(recipe))
            with self.assertRaises(AssertionError):
                verify_smoke.main(root, reader=self.reader)


if __name__ == '__main__':
    unittest.main()
