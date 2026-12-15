"""Prospective OpenML JSC protocol. No final-test evaluation in this program."""
import argparse
import hashlib
import json
import platform
import shlex
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.nn.functional import cross_entropy

import baseline
from members import member_outputs, selections, slice_model, subset_logits

SEEDS = (1101, 1102, 1103)
SIZES = (4, 16)
RANDOM_SEEDS = tuple(range(32))
ROOT = Path('runs/jsc-v2')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def indices():
    """Exclude both previously scored sets and keep the old compact prefix in training."""
    pool, _ = train_test_split(np.arange(830000), test_size=.2, random_state=42)
    dev, _ = train_test_split(pool, test_size=8192, random_state=43)
    if digest(dev.astype('<i8').tobytes()) != '479ce3f3835f81fc8d306f8a5c774f96d7a3213d7d8a2b940b39565ad7fb1d86':
        raise ValueError('Unexpected historical training pool')
    train, checkpoint, pruning, final = np.split(dev, [524288, 557056, 589824])
    return dict(train=train, checkpoint=checkpoint, pruning=pruning, final=final)


def manifest(splits):
    return dict(dataset='OpenML 42468 v1', md5=baseline.MD5, protocol='jsc-v2',
                encoding='zero-based ARFF data rows, ordered little-endian int64',
                splits={k: dict(n=len(a), sha256=digest(a.astype('<i8').tobytes()))
                        for k, a in splits.items()})


def configuration(n, seed, smoke=False):
    if n not in SIZES or seed not in SEEDS:
        raise ValueError('Unplanned size or seed')
    c = baseline.config(argparse.Namespace(mnist=False, members=n, seed=seed, member_bits=2,
                                           epochs=20 if smoke else 100, aggregation='mean',
                                           limit=2048 if smoke else 524288))
    c.update(protocol='jsc-v2', family='NeuraLUT-XS', shuffle_seed=seed+10000, smoke=smoke)
    return c


def prepare(root):
    splits = indices()
    _, _, ids = baseline.read_jets(baseline.DATA)
    if not np.array_equal(ids, np.arange(830000)):
        raise ValueError('Source shape or duplicate policy changed')
    plan = [configuration(n, s) for s in SEEDS for n in SIZES]
    root.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(root/'indices.npz', **splits)
    baseline.dump(root/'manifest.json', manifest(splits))
    baseline.dump(root/'plan.json', plan)


def load_indices(root):
    expected = indices()
    if json.loads((root/'manifest.json').read_text()) != manifest(expected):
        raise ValueError('Manifest mismatch')
    with np.load(root/'indices.npz', allow_pickle=False) as saved:
        if set(saved.files) != set(expected) or any(
                saved[k].dtype != a.dtype or not np.array_equal(saved[k], a)
                for k, a in expected.items()):
            raise ValueError('Wrong split indices')
    return expected


def active_rows(splits, smoke):
    if smoke:
        t = splits['train']
        return dict(train=t[:2048], checkpoint=t[2048:3072], pruning=t[3072:4096])
    return {key: splits[key] for key in ('train', 'checkpoint', 'pruning')}


def partitions(x, y, splits, smoke, select):
    """Only transform the requested roles. Smoke uses three disjoint training slices."""
    active = active_rows(splits, smoke)
    scaler = StandardScaler().fit(x[active['train']])

    def get(rows):
        return torch.from_numpy(scaler.transform(x[rows])), torch.from_numpy(y[rows]), rows

    roles = ('checkpoint', 'pruning') if select else ('train', 'checkpoint')
    return tuple(get(active[role]) for role in roles)


def costs(c, train_size):
    steps = (train_size + c['batch_size'] - 1)//c['batch_size']
    return dict(updates=steps*c['epochs'], train_examples=train_size*c['epochs'],
                member_examples=train_size*c['epochs']*c['ensemble_size'])


def provenance():
    return dict(commit=baseline.git('rev-parse', 'HEAD'), dirty=bool(baseline.git('status', '--porcelain')),
                command=shlex.join(sys.argv), python=sys.version, platform=platform.platform(),
                threads=torch.get_num_threads(), device='cpu',
                versions={k: version(k) for k in ('numpy', 'pandas', 'scikit-learn', 'torch', 'brevitas')})


def train_run(out, c, splits, train, checkpoint):
    active = active_rows(splits, c['smoke'])
    if not (np.array_equal(train[2], active['train']) and
            np.array_equal(checkpoint[2], active['checkpoint'])):
        raise ValueError('Unexpected training or checkpoint rows')
    out.mkdir(exist_ok=False)
    record = dict(**provenance(), config=c, data=manifest(splits), status='running',
                  active_rows=manifest(active)['splits'],
                  selection='first maximum checkpoint correct', scaler='StandardScaler on train only')
    baseline.dump(out/'run.json', record)
    cpu = time.process_time()
    elapsed = baseline.fit(c, train, checkpoint, out)
    cpu = time.process_time()-cpu
    model, epoch, metrics = baseline.restore(out, c, checkpoint)
    history = [json.loads(row) for row in (out/'epochs.jsonl').read_text().splitlines()]
    best = max(history, key=lambda row: row['validation']['correct'])
    if (len(history) != c['epochs'] or epoch != best['epoch'] or metrics != best['validation']):
        raise ValueError('Checkpoint selection mismatch')
    record.update(status='complete', best_epoch=epoch, checkpoint=metrics,
                  sha256=digest((out/'best.pt').read_bytes()),
                  cost=dict(**costs(c, len(train[0])), wall_seconds=elapsed, cpu_seconds=cpu,
                            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    baseline.dump(out/'run.json', record)
    print(record['cost'])


def measure(logits, codes, y):
    pred = logits.argmax(1)
    counts = torch.bincount(y, minlength=5)
    if not counts.all():
        raise ValueError('All five classes required for study metrics')
    recall = torch.bincount(y[pred == y], minlength=5) / counts
    ties = (codes == codes.amax(1, keepdim=True)).sum(1) > 1
    changed = codes.argmax(1) != pred
    if (changed & ~ties).any():
        raise ValueError('Non-tied integer prediction differs')
    correct = int((pred == y).sum())
    return dict(correct=correct, accuracy_pct=100*correct/len(y),
                loss=cross_entropy(logits, y).item(), recall=recall.tolist(),
                macro_auc=roc_auc_score(y.numpy(), logits.softmax(1).numpy(), multi_class='ovr'),
                code_correct=int((codes.argmax(1) == y).sum()),
                code_ties=int(ties.sum()), code_argmax_changes=int(changed.sum()))


@torch.no_grad()
def select_run(out, c, splits, checkpoint, pruning):
    active = active_rows(splits, c['smoke'])
    if not (np.array_equal(checkpoint[2], active['checkpoint']) and
            np.array_equal(pruning[2], active['pruning'])):
        raise ValueError('Unexpected selection rows')
    record = json.loads((out/'run.json').read_text())
    if (record['status'] != 'complete' or record['config'] != c or record['data'] != manifest(splits)
            or record['active_rows'] != manifest(active)['splits']
            or record['sha256'] != digest((out/'best.pt').read_bytes())):
        raise ValueError('Model, checkpoint or data protocol mismatch')
    model, epoch, metrics = baseline.restore(out, c, checkpoint)
    if epoch != record['best_epoch'] or metrics != record['checkpoint']:
        raise ValueError('Selection checkpoint mismatch')
    start = time.monotonic()
    x, y, rows = pruning
    scores = torch.cat([member_outputs(model, b) for b in x.split(c['batch_size'])])
    full = subset_logits(scores, range(model.num_models), c['aggregation'])
    for b, cached in zip(x.split(c['batch_size']), full.split(c['batch_size'])):
        torch.testing.assert_close(baseline.logits(model, b), cached, rtol=0, atol=0)
    scale, _ = model.output_quant_layer.output_quant.get_scale_factor_bits()
    codes = (scores/scale).round()
    torch.testing.assert_close(codes*scale, scores, atol=1e-6, rtol=1e-6)
    paths = selections(scores, y, c['aggregation'], RANDOM_SEEDS)
    # Check a prespecified physical reduction on every pruning batch before caching metrics.
    retained = paths['greedy'][1 if model.num_models == 4 else 3]
    small = slice_model(model, retained)
    for b, batch_scores in zip(x.split(c['batch_size']), scores.split(c['batch_size'])):
        torch.testing.assert_close(member_outputs(small, b), batch_scores[:, retained, :],
                                   rtol=0, atol=0)
        torch.testing.assert_close(baseline.logits(small, b),
                                   subset_logits(batch_scores, retained, c['aggregation']),
                                   rtol=0, atol=0)
    results = {}
    for ids in sorted({tuple(s) for path in paths.values() for s in path}):
        logits = subset_logits(scores, ids, c['aggregation'])
        results[','.join(map(str, ids))] = measure(logits, codes[:, ids, :].sum(1), y)
    result = dict(**provenance(), checkpoint_sha256=record['sha256'], smoke=c['smoke'],
                  role='smoke_train_slice' if c['smoke'] else 'pruning', n=len(rows),
                  rows_sha256=digest(rows.astype('<i8').tobytes()), paths=paths,
                  verified_slice=retained, metrics=results, seconds=time.monotonic()-start)
    with (out/'selection.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print('Selection diagnostics only', len(results), 'distinct subsets')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('stage', choices=['prepare', 'train', 'select'])
    parser.add_argument('--members', type=int, choices=SIZES)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    root = args.root
    if args.stage == 'prepare':
        prepare(root)
        return
    if args.members is None or args.seed is None:
        parser.error('Specify one --members and --seed pair')
    c = configuration(args.members, args.seed, args.smoke)
    if configuration(args.members, args.seed) not in json.loads((root/'plan.json').read_text()):
        parser.error('Current recipe disagrees with the prepared plan')
    splits = load_indices(root)
    x, y, ids = baseline.read_jets(baseline.DATA)
    if not np.array_equal(ids, np.arange(830000)):
        raise ValueError('Rows changed')
    out = root / (('smoke-' if args.smoke else '') + f'xs{args.members}-{args.seed}')
    selecting = args.stage == 'select'
    data = partitions(x, y, splits, args.smoke, selecting)
    if selecting:
        select_run(out, c, splits, *data)
    else:
        train_run(out, c, splits, *data)


if __name__ == '__main__':
    main()
