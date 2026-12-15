import tarfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from utils_pt import emd, normalize


class TransportTests(unittest.TestCase):
    def test_known_transport(self):
        a, b = np.eye(48)[:2]
        self.assertAlmostEqual(emd(a, 3*a), 0)
        # Cell centers 0 and 1 are two small-cell distance units apart.
        self.assertAlmostEqual(emd(a, b), 2)
        self.assertAlmostEqual(emd(a, (a+b)/2), 1)
        self.assertEqual(emd(0*a, b), -1)  # legacy sentinels, not physical EMD
        self.assertEqual(emd(a, 0*b), -.5)

    @unittest.skipUnless(Path('runs/hgcal.tar.gz').exists(), 'optional UCSD archive')
    def test_real_energy_normalization(self):
        name = 'hgcal22data_signal_driven_ttbar_v11/nElinks_5/5Elinks_data.csv'
        with tarfile.open('runs/hgcal.tar.gz') as archive:
            cols = [f'CALQ_{i}' for i in range(48)]
            with archive.extractfile(name) as f:
                # Use the tail, away from the legacy first-20% holdout.
                raw = np.empty((0, 48), dtype='float32')
                for chunk in pd.read_csv(f, usecols=cols, chunksize=50000, dtype='float32'):
                    tail = chunk[cols].to_numpy()
                    raw = np.vstack((raw, tail[tail.sum(1) > 0][-32:]))[-32:]
        self.assertEqual(raw.shape, (32, 48))
        norm, _, _ = normalize(raw.copy())
        self.assertTrue(((norm.sum(1) >= 1) & (norm.sum(1) < 2)).all())
        for x, y in zip(raw, norm):
            self.assertAlmostEqual(emd(x, y), 0, places=6)
