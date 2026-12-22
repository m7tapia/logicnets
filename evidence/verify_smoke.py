"""Independent audit of study.py smoke runs (train, select, explore).

Recomputes the protocol from first principles instead of calling study.py,
members.py or baseline.py: split permutations, smoke rows, train-only
standardization, batch-order hashes, learning rates, first-maximum checkpoint
selection (also for budget snapshots), post-quantization member scores, mean or
summed aggregation, tie-split credit, ranking, greedy, random and exhaustive
paths, the frozen pruning reference and exploration reuse. Only the model
definition (ensemble.AveragingJetNeqModel) is shared with the code under audit.
Supports jsc-v3 (OpenML, runs/jets.arff) and jsc-cernbox-v1 (runs/jsc_cernbox.h5)
roots and reads only the 5,120 smoke rows of either file.

    PYTHONPATH=src:examples/jet_substructure:examples \\
        python evidence/verify_smoke.py <root> [smoke-xs4-1101 ...]

The jsc-v2 version of this script is at commit ddf317f6.
"""
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from ensemble import AveragingJetNeqModel

N_ROWS = 830000
MD5 = 'b0cade1d843feb6199c746918453c378'
CLASSES = 'gqwzt'
ROLES = (('train', 524288), ('checkpoint', 32768), ('pruning', 16384), ('explore', 16384))
SMOKE = (('train', 2048), ('checkpoint', 1024), ('pruning', 1024), ('explore', 1024))
PRIMARY = {1: 1, 4: 2, 8: 4, 16: 4}
UNITS = 60  # lcm(1..5): exact tie credit for five classes
EVIDENCE = Path(__file__).resolve().parent / 'jsc-v3.json'
CERN_EVIDENCE = Path(__file__).resolve().parent / 'jsc-cernbox-v1.json'
CERN_ROWS = 986806
CERN_SHA256 = 'a589f4dc6efd708a75ba423c41154cd085ac6de507c4aedade661de5e53ad78d'
CERN_ROLES = (('checkpoint', 32768), ('pruning', 32768), ('explore', 32768), ('reserve', 65536))
# The 16 LogicNets JSC inputs and five one-hot labels, written out here on purpose.
CERN_FEATURES = ('j_zlogz j_c1_b0_mmdt j_c1_b1_mmdt j_c1_b2_mmdt j_c2_b1_mmdt j_c2_b2_mmdt j_d2_b1_mmdt '
                 'j_d2_b2_mmdt j_d2_a1_b1_mmdt j_d2_a1_b2_mmdt j_m2_b1_mmdt j_m2_b2_mmdt j_n2_b1_mmdt '
                 'j_n2_b2_mmdt j_mass_mmdt j_multiplicity').split()
CERN_LABELS = ['j_g', 'j_q', 'j_w', 'j_z', 'j_t']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def protocol_rows():
    """Rebuild every role from the two NumPy permutations behind train_test_split."""
    raw = np.random.RandomState(42).permutation(N_ROWS)
    test, pool = raw[:166000], raw[166000:]
    order = np.random.RandomState(43).permutation(len(pool))
    validation, dev = pool[order[:8192]], pool[order[8192:]]
    roles, start = {}, 0
    for name, n in ROLES:
        roles[name] = dev[start:start + n]
        start += n
    reserved = dev[start:]
    assert len(reserved) == 65984
    used = np.concatenate([test, validation, *roles.values()])
    assert len(np.unique(np.concatenate([used, reserved]))) == N_ROWS
    expected = json.loads(EVIDENCE.read_text())['splits']
    for name, ids in roles.items():
        assert expected[name] == dict(n=len(ids), sha256=sha(ids.astype('<i8').tobytes())), name
    return roles, smoke_rows(roles), reserved


def smoke_rows(roles):
    smoke, start = {}, 0
    for name, n in SMOKE:
        smoke[name] = roles['train'][start:start + n]
        start += n
    return smoke


def cernbox_rows():
    """train_test_split(test_size=.2, seed 42) is permutation(42) with the test first."""
    raw = np.random.RandomState(42).permutation(CERN_ROWS)
    n_test = -(-CERN_ROWS * 2 // 10)  # ceil(0.2 * N), as scikit-learn rounds the test size
    test, pool = raw[:n_test], raw[n_test:]
    dev = pool[np.random.RandomState(43).permutation(len(pool))]
    held, start = {}, 0
    for name, n in CERN_ROLES:
        held[name] = dev[start:start + n]
        start += n
    roles = dict(train=dev[start:], **{k: held[k] for k in ('checkpoint', 'pruning', 'explore')})
    reserved = dict(final_test=test, reserve=held['reserve'])
    assert len(np.unique(np.concatenate([*roles.values(), *reserved.values()]))) == CERN_ROWS
    expected = json.loads(CERN_EVIDENCE.read_text())
    for group, ids_by_role in (('splits', roles), ('reserved', reserved)):
        for name, ids in ids_by_role.items():
            assert expected[group][name] == dict(n=len(ids), sha256=sha(ids.astype('<i8').tobytes())), name
    assert n_test == 197362
    return roles, smoke_rows(roles), np.concatenate(list(reserved.values()))


def read_cernbox(path, ids):
    import h5py
    assert sha(Path(path).read_bytes()) == CERN_SHA256, 'Expected the CERNBox jvFd5MoWhGs1l5v file'
    order = np.argsort(ids)
    with h5py.File(path, 'r') as f:
        table = f['t_allpar_new'].fields(CERN_FEATURES + CERN_LABELS)[np.asarray(ids)[order]]
    x, y = np.empty((len(ids), 16), np.float32), np.empty(len(ids), np.int64)
    x[order] = np.stack([table[k] for k in CERN_FEATURES], 1)
    onehot = np.stack([table[k] for k in CERN_LABELS], 1)
    assert (onehot.sum(1) == 1).all()
    y[order] = onehot.argmax(1)
    return x, y


def read_rows(path, ids):
    """Return float32 features and labels for ids, in the order given."""
    digest = hashlib.md5()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    assert digest.hexdigest() == MD5, 'Expected OpenML 42468 v1'
    wanted, found = set(int(i) for i in ids), {}
    with open(path) as stream:
        for line in stream:
            if line.strip() == '@DATA':
                break
        for i, line in enumerate(stream):
            if i in wanted:
                found[i] = line.strip().split(',')
    assert len(found) == len(wanted)
    x = np.array([found[int(i)][:-1] for i in ids], dtype=np.float32)
    y = np.array([CLASSES.index(found[int(i)][-1]) for i in ids], dtype=np.int64)
    return x, y


def standardize(x, n_train):
    """Train-only z-scores, population standard deviation, as float32."""
    train = x[:n_train].astype(np.float64)
    mean, std = train.mean(0), train.std(0)
    assert (std > 0).all()
    return ((x - mean) / std).astype(np.float32)


def tie_credit(codes, labels):
    """Total credit in 1/60 units: a true class among t tied maxima earns 60/t."""
    top = codes == codes.max(1, keepdims=True)
    t = top.sum(1)
    return int(np.sum(top[np.arange(len(labels)), labels] * (UNITS // t)))


def tie_pct(codes, labels):
    return 100 * tie_credit(codes, labels) / (len(labels) * UNITS)


def member_scores(model, x):
    """[rows, members, classes] after the common output quantizer, rebuilt by hand."""
    n, width = model.num_models, model.input_length
    with torch.no_grad():
        routed = model.ensemble[0](x)
        raw = torch.cat([model.ensemble[j + 1](routed[:, j*width:(j+1)*width]) for j in range(n)], 1)
        return model.ensemble[-1](raw).reshape(len(x), n, model.output_length)


def subset_mean(scores, ids, aggregation='mean'):
    total = scores[:, sorted(ids), :].sum(1)
    return total / len(ids) if aggregation == 'mean' else total


def expected_paths(scores, codes, labels, n, aggregation):
    members = list(range(n))
    acc = [tie_credit(codes[:, i, :], labels) for i in members]
    rank = sorted(members, key=lambda i: (-acc[i], i))
    paths = {'accuracy': [sorted(rank[:k]) for k in range(1, n + 1)]}
    for seed in range(32):
        order = random.Random(seed).sample(members, n)
        paths[f'random-{seed}'] = [sorted(order[:k]) for k in range(1, n + 1)]
    y = torch.from_numpy(labels)

    def loss(ids):
        return cross_entropy(subset_mean(scores, ids, aggregation), y).item()

    keep, greedy = members, [members]
    while len(keep) > 1:
        losses = [loss(keep[:j] + keep[j+1:]) for j in range(len(keep))]
        j = losses.index(min(losses))  # first minimum: lowest ID on ties
        keep = keep[:j] + keep[j+1:]
        greedy.append(keep)
    paths['greedy'] = greedy[::-1]
    sizes = range(1, n + 1) if n == 4 else [PRIMARY[n]]
    paths['exhaustive'] = [list(s) for k in sizes for s in itertools.combinations(members, k)]
    return paths


def check_role(report, scores, scale, labels, n, aggregation, frozen=None):
    codes = (scores / scale).round().numpy().astype(np.int64)
    y = torch.from_numpy(labels)
    paths = frozen['paths'] if frozen else expected_paths(scores, codes, labels, n, aggregation)
    assert report['paths'] == paths, 'Selection paths differ from the independent recomputation'
    subsets = sorted({tuple(s) for p in paths.values() for s in p})
    assert set(report['metrics']) == {','.join(map(str, s)) for s in subsets}
    for s in subsets:
        got = report['metrics'][','.join(map(str, s))]
        logits = subset_mean(scores, s, aggregation)
        total = codes[:, list(s), :].sum(1)
        assert got['correct'] == int((logits.argmax(1) == y).sum())
        assert got['code_correct'] == int((total.argmax(1) == labels).sum())
        assert abs(got['tie_split_accuracy_pct'] - tie_pct(total, labels)) < 1e-9
        assert abs(got['loss'] - cross_entropy(logits, y).item()) <= 1e-6
        top = (total == total.max(1, keepdims=True)).sum(1) > 1
        assert got['code_ties'] == int(top.sum())
    k = PRIMARY[n]
    primary = [s for s in paths['exhaustive'] if len(s) == k]
    reference = frozen['primary']['pruning_min_loss_ids'] if frozen else min(
        primary, key=lambda s: (report['metrics'][','.join(map(str, s))]['loss'], s))
    assert report['primary']['pruning_min_loss_ids'] == reference
    assert report['primary']['count'] == len(primary)
    return len(subsets)


def verify(root, name, data, reader, orders_by_seed, recipe=None):
    out = root / name
    n, seed = (int(v) for v in name.removeprefix('smoke-xs').split('-'))
    run = json.loads((out / 'run.json').read_text())
    c = run['config']
    assert run['status'] == 'complete' and c['smoke'] and c['ensemble_size'] == n and c['seed'] == seed
    assert c['primary_retained'] == PRIMARY[n]
    if recipe is None:  # jsc-v3 roots prepared before recipes existed
        assert c['aggregation'] == 'mean' and c['shared_output_bitwidth'] == 2
    else:
        assert c['dataset'] == recipe['dataset'] and c['aggregation'] == recipe['aggregation']
        assert c['shared_output_bitwidth'] == recipe['member_bits'] and c['epochs'] == 20
        assert n in recipe['sizes'] and seed in recipe['seeds']
    # The archived common output quantizer stays at 2 bits in every recipe.
    assert c['output_bitwidth'] == 2 and c['input_bitwidth'] == 2 and c['hidden_layers'] == [64]
    agg = c['aggregation']
    assert run['sha256'] == sha((out / 'best.pt').read_bytes())
    for role, ids in data.items():
        assert run['active_rows'][role] == dict(n=len(ids), sha256=sha(ids.astype('<i8').tobytes()))

    # Batch order: one generator per run seeded with seed + 10000, one randperm per epoch.
    g = torch.Generator().manual_seed(c['shuffle_seed'])
    assert c['shuffle_seed'] == seed + 10000
    orders = [sha(torch.randperm(len(data['train']), generator=g).numpy().tobytes())
              for _ in range(c['epochs'])]
    history = [json.loads(r) for r in (out / 'epochs.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in history] == list(range(1, c['epochs'] + 1))
    assert [r['permutation_sha256'] for r in history] == orders
    orders_by_seed.setdefault(seed, orders)
    assert orders_by_seed[seed] == orders, 'Batch order differs across sizes for one seed'

    # Learning rate: cosine warm restarts with a period of period_epochs, stepped per batch.
    steps = -(-len(data['train']) // c['batch_size'])
    period = steps * c['period_epochs']
    for r in history:
        if 'lr_end' in r:
            t = (steps * r['epoch']) % period
            lr = c['learning_rate'] * (1 + np.cos(np.pi * t / period)) / 2
            assert abs(r['lr_end'] - lr) <= 1e-9 * c['learning_rate'], r['epoch']

    # Checkpoint: first maximum checkpoint tie-split accuracy.
    accs = [r['validation']['tie_split_accuracy_pct'] for r in history]
    epoch = 1 + accs.index(max(accs))
    ck = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
    assert epoch == run['best_epoch'] == ck['epoch']
    assert json.loads(ck['config']) == c
    # best-eNNNN.pt: what a run stopped after NNNN epochs would have selected.
    every = c.get('snapshot_every', 0)
    snaps = sorted(out.glob('best-e*.pt'))
    assert [p.name for p in snaps] == [f'best-e{e:04d}.pt' for e in range(every, c['epochs'] + 1, every)] if every else not snaps
    for p in snaps:
        stop = int(p.stem.removeprefix('best-e'))
        snap = torch.load(p, map_location='cpu', weights_only=True)
        assert snap['epoch'] == 1 + accs[:stop].index(max(accs[:stop])), p.name

    order = np.concatenate([data[r] for r, _ in SMOKE])
    x, y = reader(order)
    x = torch.from_numpy(standardize(x, len(data['train'])))
    rows = dict(zip([r for r, _ in SMOKE], np.split(np.arange(len(order)), np.cumsum([m for _, m in SMOKE])[:-1])))
    model = AveragingJetNeqModel(dict(c, gpu=False), n).eval()
    model.load_state_dict(ck['weights'], strict=True)
    scale = model.output_quant_layer.output_quant.get_scale_factor_bits()[0].item()

    def scores_for(role):
        return member_scores(model, x[rows[role]]), y[rows[role]]

    s, labels = scores_for('checkpoint')
    codes = (s / scale).round().numpy().astype(np.int64).sum(1)
    full = subset_mean(s, range(n), agg)
    assert run['checkpoint']['correct'] == int((full.argmax(1).numpy() == labels).sum())
    assert abs(run['checkpoint']['loss'] - cross_entropy(full, torch.from_numpy(labels)).item()) <= 1e-6
    assert abs(run['checkpoint']['tie_split_accuracy_pct'] - tie_pct(codes, labels)) < 1e-9
    assert abs(run['checkpoint']['tie_split_accuracy_pct'] - history[epoch-1]['validation']['tie_split_accuracy_pct']) < 1e-12

    selection = (out / 'selection.json').read_bytes()
    assert (out / 'selection.sha256').read_text().strip() == sha(selection)
    selection = json.loads(selection)
    explore = json.loads((out / 'exploration.json').read_text())
    assert selection['role'] == 'pruning' and explore['role'] == 'explore'
    assert explore['selection_sha256'] == sha((out / 'selection.json').read_bytes())
    counts = []
    for role, report, frozen in (('pruning', selection, None), ('explore', explore, selection)):
        s, labels = scores_for(role)
        assert report['checkpoint_sha256'] == run['sha256']
        assert report['rows'] == run['active_rows'][role]
        assert report['cache_sha256'] == sha((out / f'{role}-members.npz').read_bytes())
        with np.load(out / f'{role}-members.npz', allow_pickle=False) as cache:
            np.testing.assert_array_equal(cache['ids'], data[role])
            np.testing.assert_array_equal(cache['labels'], labels)
            assert float(cache['scale']) == scale
            cached = torch.from_numpy(cache['scores'])
        # Codes must agree exactly; float scores to rounding of the scaler arithmetic.
        torch.testing.assert_close((cached / scale).round(), (s / scale).round(), rtol=0, atol=0)
        torch.testing.assert_close(cached, s, rtol=1e-6, atol=1e-6)
        counts.append(check_role(report, s, scale, labels, n, agg, frozen))
    if run['threads'] != 4:
        print(f'WARNING {name}: trained with {run["threads"]} threads; bitwise replay assumes 4')
    if run['dirty']:
        print(f'WARNING {name}: trained from a dirty worktree (acceptable for practice only)')
    print(f'{name}: epoch {epoch}, checkpoint {run["checkpoint"]["tie_split_accuracy_pct"]:.3f}% tie-split, '
          f'{counts[0]} pruning / {counts[1]} exploration subsets match, reference '
          f'{selection["primary"]["pruning_min_loss_ids"]}, sha256 {run["sha256"][:12]}')


def main(root, names=(), reader=None):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    recipe = json.loads((root / 'recipe.json').read_text()) if (root / 'recipe.json').exists() else None
    if manifest['protocol'] == 'jsc-cernbox-v1':
        assert recipe and recipe['dataset'] == 'cernbox'
        roles, smoke, reserved = cernbox_rows()
        evidence = CERN_EVIDENCE
        default = lambda ids: read_cernbox('runs/jsc_cernbox.h5', ids)
    else:
        assert manifest['protocol'] == 'jsc-v3' and (recipe is None or recipe['dataset'] == 'openml')
        roles, smoke, reserved = protocol_rows()
        evidence = EVIDENCE
        default = lambda ids: read_rows('runs/jets.arff', ids)
    with np.load(root / 'indices.npz', allow_pickle=False) as saved:
        assert set(saved.files) == set(roles), 'indices.npz must hold exactly the four v3 roles'
        for k, ids in roles.items():
            np.testing.assert_array_equal(saved[k], ids)
    assert manifest == json.loads(evidence.read_text())
    print(f'Rebuilt all four {manifest["protocol"]} roles from raw permutations; '
          f'{len(reserved)} held-out rows are excluded')
    reader = reader or default
    names = list(names) or sorted(p.name for p in root.glob('smoke-xs*-*') if p.is_dir())
    assert names, 'No smoke runs found'
    orders = {}
    for name in names:
        verify(root, name, smoke, reader, orders, recipe)
    return names


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions for this audit')
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    torch.set_num_threads(4)
    main(sys.argv[1], sys.argv[2:])
