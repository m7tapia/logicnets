"""Check local runs against raw labels without importing torch or the training code."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def audit(root, jets):
    run = json.loads((root / 'run.json').read_text())
    assert run['status'] == 'complete' and not run['dirty']
    rows = [json.loads(line) for line in (root / 'epochs.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in rows] == list(range(1, run['config']['epochs'] + 1))
    selected = max(rows, key=lambda r: r['validation']['correct'])
    assert selected['epoch'] == run['best_epoch'] and selected['validation'] == run['validation']
    assert hashlib.sha256((root/'best.pt').read_bytes()).hexdigest() == run['sha256']
    if 'test' not in run:
        assert not (root/'predictions.npz').exists()
        print(root, 'validation only', selected['epoch'], selected['validation']['accuracy'])
        return
    if run['dataset'] == 'MNIST IDX':
        raw = Path('examples/mnist/mnist_data/MNIST/raw/t10k-labels-idx1-ubyte.gz')
        labels = np.frombuffer(gzip.decompress(raw.read_bytes()), dtype='u1', offset=8)
        ids = np.arange(60000, 70000)
    else:
        ids = np.random.RandomState(42).permutation(830000)[:166000]
        labels = jets[ids]
    with np.load(root/'predictions.npz') as saved:
        np.testing.assert_array_equal(saved['row'], ids)
        np.testing.assert_array_equal(saved['truth'], labels)
        pred = saved['prediction']
        assert pred.shape == labels.shape and pred.min() >= 0 and pred.max() <= labels.max()
        correct = np.count_nonzero(pred == labels)
    test = run['test']
    assert (correct, len(ids), 100*correct/len(ids)) == (test['correct'], test['n'], test['accuracy'])
    print(root, 'epoch', selected['epoch'], correct, '/', len(ids), test['accuracy'])


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) < 2:
        sys.exit('Use python evidence/audit.py runs/<id> ... without -O')
    with open('runs/jets.arff', 'rb') as stream:
        labels = np.fromiter((b'gqwzt'.index(line.rstrip()[-1:]) for line in stream
                              if line.strip() and not line.startswith(b'@')), dtype='u1')
    assert len(labels) == 830000
    for path in sys.argv[1:]:
        audit(Path(path), labels)
