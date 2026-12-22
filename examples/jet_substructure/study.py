"""Prospective OpenML JSC protocol. No final-test evaluation in this program."""
import argparse
import hashlib
import json
import math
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
from members import member_outputs, selections, slice_model, subset_logits, tie_split_accuracy

SEEDS = (1101, 1102, 1103)
PRIMARY = {4: 2, 8: 4, 16: 4}
SIZES = tuple(PRIMARY)
RANDOM_SEEDS = tuple(range(32))
ROOT = Path('runs/jsc-v3')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def indices():
    """Exclude both previously scored sets and keep the old compact prefix in training."""
    pool, _ = train_test_split(np.arange(830000), test_size=.2, random_state=42)
    dev, _ = train_test_split(pool, test_size=8192, random_state=43)
    # Only the existing development prefix is in scope. Leave the reserved tail out.
    train, checkpoint, pruning, explore = np.split(dev[:589824], [524288, 557056, 573440])
    return dict(train=train, checkpoint=checkpoint, pruning=pruning, explore=explore)


def manifest(splits):
    return dict(dataset='OpenML 42468 v1', md5=baseline.MD5, protocol='jsc-v3',
                encoding='zero-based ARFF data rows, ordered little-endian int64',
                splits={k: dict(n=len(a), sha256=digest(a.astype('<i8').tobytes()))
                        for k, a in splits.items()})


def configuration(n, seed, smoke=False):
    if n not in SIZES or seed not in SEEDS:
        raise ValueError('Unplanned size or seed')
    c = baseline.config(argparse.Namespace(mnist=False, members=n, seed=seed, member_bits=2,
                                           epochs=20 if smoke else 100, aggregation='mean',
                                           limit=2048 if smoke else 524288))
    c.update(protocol='jsc-v3', family='NeuraLUT-XS', shuffle_seed=seed+10000, smoke=smoke,
             accuracy_rule='tie_split', primary_retained=PRIMARY[n])
    return c


def prepare(root):
    splits = indices()
    reference = Path(__file__).resolve().parents[2]/'evidence/jsc-v3.json'
    if json.loads(reference.read_text()) != manifest(splits):
        raise ValueError('Development IDs differ from the committed protocol')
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
        return dict(train=t[:2048], checkpoint=t[2048:3072], pruning=t[3072:4096], explore=t[4096:5120])
    return {key: splits[key] for key in ('train', 'checkpoint', 'pruning', 'explore')}


def partitions(active, role):
    """Fit only on training rows and parse one other role, preserving ID order."""
    if role not in ('checkpoint', 'pruning', 'explore'):
        raise ValueError('Unknown study role')
    requested = np.concatenate((active['train'], active[role]))
    x, y, ids = baseline.read_jets(baseline.DATA, rows=requested)
    if not np.array_equal(ids, requested):
        raise ValueError('Rows changed')
    n = len(active['train'])
    scaler = StandardScaler().fit(x[:n])

    def get(section):
        return (torch.from_numpy(scaler.transform(x[section])),
                torch.from_numpy(y[section]), ids[section])

    other = get(slice(n, None))
    return (get(slice(n)), other) if role == 'checkpoint' else other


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
                  selection='first maximum checkpoint tie-split accuracy', scaler='StandardScaler on train only')
    baseline.dump(out/'run.json', record)
    cpu = time.process_time()
    elapsed = baseline.fit(c, train, checkpoint, out)
    cpu = time.process_time()-cpu
    model, epoch, metrics = baseline.restore(out, c, checkpoint)
    history = [json.loads(row) for row in (out/'epochs.jsonl').read_text().splitlines()]
    best = max(history, key=lambda row: row['validation']['tie_split_accuracy_pct'])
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
    return dict(tie_split_accuracy_pct=100*tie_split_accuracy(codes, y).item(),
                correct=correct, accuracy_pct=100*correct/len(y),
                loss=cross_entropy(logits, y).item(), recall=recall.tolist(),
                macro_auc=roc_auc_score(y.numpy(), logits.softmax(1).numpy(), multi_class='ovr'),
                code_correct=int((codes.argmax(1) == y).sum()),
                code_ties=int(ties.sum()), code_argmax_changes=int(changed.sum()))


def checked_run(out, c, splits):
    record = json.loads((out/'run.json').read_text())
    active = active_rows(splits, c['smoke'])
    if (record['status'] != 'complete' or record['config'] != c or record['data'] != manifest(splits)
            or record['active_rows'] != manifest(active)['splits']
            or record['sha256'] != digest((out/'best.pt').read_bytes())):
        raise ValueError('Model, checkpoint or data protocol mismatch')
    return record


@torch.no_grad()
def cached_members(out, record, active, role):
    """Persist one role per checkpoint. A cache hit needs neither source data nor a forward."""
    if role not in ('pruning', 'explore'):
        raise ValueError('Unsupported cache role')
    c = record['config']
    rows = active[role]
    path = out/f'{role}-members.npz'
    key = dict(role=role, checkpoint=record['sha256'], config=c,
               rows=record['active_rows'][role], train=record['active_rows']['train'])
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if (json.loads(str(saved['key'])) != key or not np.array_equal(saved['ids'], rows)):
                raise ValueError('Wrong cache metadata or row order')
            scores = torch.from_numpy(saved['scores'])
            labels = torch.from_numpy(saved['labels'])
            scale = float(saved['scale'])
            if str(saved['checksum']) != cache_digest(scores, labels, scale):
                raise ValueError('Corrupt member cache')
    else:
        x, labels, ids = partitions(active, role)
        if not np.array_equal(ids, rows):
            raise ValueError('Unexpected cache rows')
        state = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
        if (json.loads(state['config']) != c or state['epoch'] != record['best_epoch']
                or json.loads(state['validation']) != record['checkpoint']):
            raise ValueError('Checkpoint metadata mismatch')
        model = baseline.build(c).eval()
        model.load_state_dict(state['weights'], strict=True)
        scale = model.output_quant_layer.output_quant.get_scale_factor_bits()[0].item()
        retained = list(range(c['primary_retained']))
        small = slice_model(model, retained)
        batches = []
        for batch in x.split(c['batch_size']):
            scores = member_outputs(model, batch)
            for net, subset in ((model, range(model.num_models)), (small, retained)):
                torch.testing.assert_close(baseline.logits(net, batch),
                                           subset_logits(scores, subset, c['aggregation']),
                                           rtol=0, atol=0)
            torch.testing.assert_close(member_outputs(small, batch), scores[:, retained, :],
                                       rtol=0, atol=0)
            batches.append(scores)
        scores = torch.cat(batches)
    if (scores.shape != (len(rows), c['ensemble_size'], 5) or scores.dtype != torch.float32
            or labels.shape != (len(rows),) or labels.dtype != torch.long
            or not (0 < scale < math.inf) or not torch.isfinite(scores).all()
            or (labels < 0).any() or (labels > 4).any()):
        raise ValueError('Invalid cached scores, labels or scale')
    codes = (scores/scale).round()
    torch.testing.assert_close(codes*scale, scores, atol=1e-6, rtol=1e-6)
    if (codes < -2).any() or (codes > 1).any():
        raise ValueError('Expected signed two-bit codes')
    if not path.exists():
        with path.open('xb') as f:
            np.savez_compressed(f, scores=scores.numpy(), labels=labels.numpy(), scale=scale,
                                ids=rows, key=json.dumps(key, sort_keys=True),
                                checksum=cache_digest(scores, labels, scale))
    return scores, codes, labels, digest(path.read_bytes())


def cache_digest(scores, labels, scale):
    h = hashlib.sha256(scores.numpy().tobytes())
    h.update(labels.numpy().tobytes())
    h.update(np.float64(scale).tobytes())
    return h.hexdigest()


def subset_key(ids):
    return ','.join(map(str, ids))


def compare_primary(paths, metrics, k, reference=None):
    """Pick the exhaustive CE reference on pruning only. Reuse it unchanged on explore."""
    ids = [s for s in paths['exhaustive'] if len(s) == k]

    def metric(s, field):
        return metrics[subset_key(s)][field]

    def loss(s):
        return metric(s, 'loss')

    if reference is None:
        reference = min(ids, key=lambda s: (loss(s), s))
    if reference not in ids:
        raise ValueError('Reference outside primary subsets')
    base = metrics[subset_key(reference)]

    def comparison(subsets):
        ce = sum(loss(s) for s in subsets)/len(subsets)
        acc = sum(metric(s, 'tie_split_accuracy_pct') for s in subsets)/len(subsets)
        return dict(loss=ce, tie_split_accuracy_pct=acc, loss_minus_reference=ce-base['loss'],
                    accuracy_minus_reference_pp=acc-base['tie_split_accuracy_pct'])

    methods = {name: comparison([paths[name][k-1]]) for name in ('greedy', 'accuracy')}
    methods['random_mean'] = comparison([paths[f'random-{seed}'][k-1] for seed in RANDOM_SEEDS])
    methods['uniform_exact'] = comparison(ids)
    return dict(retained=k, count=len(ids), pruning_min_loss_ids=reference,
                reference_metrics=base, comparisons=methods)


@torch.no_grad()
def analyze(out, c, splits, role):
    """Freeze selection before opening the exploratory role. Never rerank on it."""
    start = time.monotonic()
    record = checked_run(out, c, splits)
    active = active_rows(splits, c['smoke'])
    selection = out/'selection.json'
    lock = out/'selection.sha256'
    reference = None
    frozen_hash = None
    if role == 'explore':
        if not selection.exists() or not lock.exists():
            raise ValueError('Freeze pruning selection before exploratory evaluation')
        payload = selection.read_bytes()
        frozen_hash = digest(payload)
        frozen = json.loads(payload)
        if (lock.read_text().strip() != frozen_hash or frozen['role'] != 'pruning'
                or frozen['checkpoint_sha256'] != record['sha256']
                or frozen['rows'] != record['active_rows']['pruning']
                or frozen['cache_sha256'] != digest((out/'pruning-members.npz').read_bytes())):
            raise ValueError('Frozen selection mismatch')
        paths = frozen['paths']
        reference = frozen['primary']['pruning_min_loss_ids']
    elif role != 'pruning':
        raise ValueError('Unknown analysis role')
    scores, codes, y, cache_hash = cached_members(out, record, active, role)
    if role == 'pruning':
        paths = selections(scores, y, c['aggregation'], RANDOM_SEEDS, c['primary_retained'])
    results = {}
    for ids in sorted({tuple(s) for path in paths.values() for s in path}):
        logits = subset_logits(scores, ids, c['aggregation'])
        results[subset_key(ids)] = measure(logits, codes[:, ids, :].sum(1), y)
    primary = compare_primary(paths, results, c['primary_retained'], reference)
    report = dict(checkpoint_sha256=record['sha256'], smoke=c['smoke'], role=role,
                  rows=record['active_rows'][role], cache_sha256=cache_hash,
                  selection_sha256=frozen_hash, paths=paths, primary=primary, metrics=results)
    target = selection if role == 'pruning' else out/'exploration.json'
    if target.exists():
        saved = json.loads(target.read_text())
        if any(saved[k] != v for k, v in report.items()):
            raise ValueError('Replay disagrees with existing report')
        if role == 'pruning' and lock.read_text().strip() != digest(target.read_bytes()):
            raise ValueError('Frozen selection mismatch')
    else:
        with target.open('x') as f:
            json.dump(dict(**report, **provenance(), seconds=time.monotonic()-start),
                      f, indent=2, allow_nan=False)
        if role == 'pruning':
            with lock.open('x') as f:
                print(digest(target.read_bytes()), file=f)
    print(role, len(results), 'distinct subsets,', primary['count'], 'at primary size')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('stage', choices=['prepare', 'train', 'select', 'explore'])
    parser.add_argument('--members', type=int, choices=SIZES)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    baseline.check_sources()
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
    out = root / (('smoke-' if args.smoke else '') + f'xs{args.members}-{args.seed}')
    if args.stage == 'train':
        data = partitions(active_rows(splits, args.smoke), 'checkpoint')
        train_run(out, c, splits, *data)
    else:
        analyze(out, c, splits, 'pruning' if args.stage == 'select' else 'explore')


if __name__ == '__main__':
    main()
