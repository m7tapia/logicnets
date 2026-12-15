"""Independent check of the 40-update smoke pair. Read only 4096 training rows into memory."""
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from ensemble import AveragingJetNeqModel


def sha(data):
    return hashlib.sha256(data).hexdigest()


def training_slices(root):
    raw = np.random.RandomState(42).permutation(830000)
    pool = raw[166000:][np.random.RandomState(43).permutation(664000)]
    dev = pool[8192:]
    with np.load(root/'indices.npz') as ids:
        ordered = np.hstack([ids[k] for k in ('train', 'checkpoint', 'pruning', 'final')])
        np.testing.assert_array_equal(ordered, dev)
        assert len(np.unique(np.r_[raw[:166000], pool[:8192], ordered])) == 830000
        for k, entry in json.loads(Path('evidence/jsc-v2.json').read_text())['splits'].items():
            assert sha(ids[k].astype('<i8').tobytes()) == entry['sha256']
    rows = set(dev[:4096])
    with open('runs/jets.arff') as stream:
        for line in stream:
            if line.strip() == '@DATA':
                break
        lookup = {i: line.strip().split(',') for i, line in enumerate(stream) if i in rows}
    x = np.array([lookup[i][:-1] for i in dev[:4096]], dtype=np.float32)
    y = torch.tensor(['gqwzt'.index(lookup[i][-1]) for i in dev[:4096]])
    train = x[:2048].astype(float)
    x -= train.mean(0)
    x /= train.std(0)
    print('Verified all four split hashes and historical exclusions')
    return torch.from_numpy(x), y, dev[3072:4096]


@torch.no_grad()
def verify(out, n, orders, x, y, ids):
    run = json.loads((out/'run.json').read_text())
    report = json.loads((out/'selection.json').read_text())
    assert run['config']['smoke'] and report['smoke']
    assert not run['dirty'] and not report['dirty'] and run['commit'] == report['commit']
    assert run['sha256'] == sha((out/'best.pt').read_bytes()) == report['checkpoint_sha256']
    assert report['rows_sha256'] == sha(ids.astype('<i8').tobytes())
    history = [json.loads(r) for r in (out/'epochs.jsonl').read_text().splitlines()]
    assert [r['permutation_sha256'] for r in history] == orders
    epoch = 1 + np.argmax([r['validation']['correct'] for r in history])
    model = AveragingJetNeqModel(run['config'], n).eval()
    ck = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(ck['weights'])
    assert epoch == ck['epoch'] == run['best_epoch']
    pred = model(x[2048:3072]).argmax(1)
    assert int((pred == y[2048:3072]).sum()) == run['checkpoint']['correct']
    route = model.ensemble[0](x[3072:])
    labels = y[3072:]
    raw = torch.cat([model.ensemble[j+1](route[:, 16*j:16*j+16]) for j in range(n)], 1)
    scores = model.ensemble[-1](raw).reshape(len(labels), n, 5)

    def logits(keep):
        return torch.stack([scores[:, j] for j in keep], 1).mean(1)

    def loss(keep):
        return float(cross_entropy(logits(keep), labels))

    paths = report['paths']
    metrics = report['metrics']
    assert set(metrics) == {','.join(map(str, s)) for path in paths.values() for s in path}
    assert len({v['loss'] for v in metrics.values()}) > 1
    for key, val in metrics.items():
        keep = list(map(int, key.split(',')))
        assert int((logits(keep).argmax(1) == labels).sum()) == val['correct']
        assert loss(keep) == val['loss']
    acc = [int((scores[:, i].argmax(1) == labels).sum()) for i in range(n)]
    rank = sorted(range(n), key=lambda i: -acc[i])
    assert paths['accuracy'] == [sorted(rank[:k]) for k in range(1, n+1)]
    keep = list(range(n))
    assert len(paths['greedy']) == n and paths['greedy'][-1] == keep
    for target in reversed(paths['greedy'][:-1]):
        current = loss(keep)
        _, remove = min((loss([j for j in keep if j != i])-current, i) for i in keep)
        keep.remove(remove)
        assert keep == target
    for seed in range(32):
        order = random.Random(seed).sample(range(n), n)
        assert [sorted(order[:k]) for k in range(1, n+1)] == paths[f'random-{seed}']
    print(f'XS{n} epoch {epoch}, {len(metrics)} subsets, physical slice {report["verified_slice"]}')
    print('Checkpoint SHA256', run['sha256'])
    print(run['cost'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions for this audit')
    torch.set_num_threads(4)
    root = Path(sys.argv[1])
    g = torch.Generator().manual_seed(11101)
    orders = [sha(torch.randperm(2048, generator=g).numpy().tobytes()) for _ in range(20)]
    print('SHA256 of concatenated epoch digests', sha(''.join(orders).encode()))
    data = training_slices(root)
    for n in (4, 16):
        verify(root/f'smoke-xs{n}-1101', n, orders, *data)
