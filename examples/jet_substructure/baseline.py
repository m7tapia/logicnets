"""Validation-selected JSC and MNIST NeuraLUT runs. No tracker or simulator needed."""
import argparse
import gzip
import hashlib
import json
import platform
import random
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.nn.functional import cross_entropy

from ensemble import AveragingJetNeqModel
from members import tie_split_accuracy

HERE = Path(__file__).parent
DATA = Path('runs/jets.arff')
MD5 = 'b0cade1d843feb6199c746918453c378'
# Positions past this prefix of the legacy training permutation are the jsc-v3
# checkpoint, pruning, exploration and reserved rows (see study.indices).
V3_TRAIN_ROWS = 524288
# Original LogicNets JSC file, linked from this example's README (CERNBox share jvFd5MoWhGs1l5v).
CERNBOX = Path('runs/jsc_cernbox.h5')
CERNBOX_SHA256 = 'a589f4dc6efd708a75ba423c41154cd085ac6de507c4aedade661de5e53ad78d'
CERNBOX_ROWS = 986806


def read_jets(path, rows=None):
    if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
        raise ValueError('Expected OpenML 42468 v1, file 21854360')
    schema = yaml.safe_load((HERE / 'config/yaml_IP_OP_config.yml').read_text())
    features = [name[2:] for name in schema['Inputs']]
    labels = [name[2:] for name in schema['Labels']]
    with path.open() as stream:
        header = []
        for line in stream:
            if line.strip() == '@DATA':
                break
            if line.startswith('@ATTRIBUTE'):
                header.append(line.split()[1])
        if header != features + ['class']:
            raise ValueError(header)
        skip = None
        if rows is not None:
            # The pinned source is a single ARFF. Parse only the requested records.
            include = np.zeros(830000, dtype=bool)
            include[rows] = True
            if include.sum() != len(rows) or (rows < 0).any():
                raise ValueError('Invalid or duplicate row ID')
            def skip(i):
                return not include[i]
        frame = pd.read_csv(stream, names=header, float_precision='round_trip', skiprows=skip)
    if frame.shape != (830000 if rows is None else len(rows), 17):
        raise ValueError(frame.shape)
    x = frame[features].astype('float32')
    y = pd.Categorical(frame['class'], categories=labels).codes.astype('int64')
    if not np.isfinite(x.values).all() or set(y) != set(range(5)):
        raise ValueError('Bad features or labels')
    # Remove repeated feature vectors before splitting, including conflicting labels.
    keep = ~x.duplicated(keep=False)
    if rows is not None:
        if not keep.all():
            raise ValueError('Unexpected duplicate vectors')
        order = np.argsort(np.argsort(rows))
        return x.values[order], y[order], rows
    return x.values[keep], y[keep], np.flatnonzero(keep)


def read_cernbox(path, rows):
    """Features and labels of the requested t_allpar_new rows, in the order given.

    Only the 16 configured features and five one-hot labels of the requested rows are
    returned; HDF5 decompresses whole 482-row chunks, so neighbouring rows are read from
    disk and discarded.
    """
    import h5py

    if hashlib.sha256(path.read_bytes()).hexdigest() != CERNBOX_SHA256:
        raise ValueError('Expected the CERNBox jvFd5MoWhGs1l5v HDF5 file')
    schema = yaml.safe_load((HERE / 'config/yaml_IP_OP_config.yml').read_text())
    features, labels = schema['Inputs'], schema['Labels']
    rows = np.asarray(rows)
    order = np.argsort(rows, kind='stable')
    ordered = rows[order]
    if (not len(rows) or rows.dtype.kind not in 'iu' or ordered[0] < 0
            or ordered[-1] >= CERNBOX_ROWS or (np.diff(ordered) == 0).any()):
        raise ValueError('Invalid or duplicate row ID')
    with h5py.File(path, 'r') as f:
        table = f['t_allpar_new']
        if table.shape != (CERNBOX_ROWS,):
            raise ValueError(table.shape)
        table = table.fields(features + labels)[ordered]
    x = np.stack([table[n] for n in features], 1).astype('float32')
    onehot = np.stack([table[n] for n in labels], 1)
    if not (np.isfinite(x).all() and np.isin(onehot, (0, 1)).all() and (onehot.sum(1) == 1).all()):
        raise ValueError('Bad features or labels')
    if pd.DataFrame(x).duplicated().any():
        raise ValueError('Unexpected duplicate vectors')
    out_x, out_y = np.empty_like(x), np.empty(len(rows), dtype='int64')
    out_x[order], out_y[order] = x, onehot.argmax(1)
    return out_x, out_y, rows


def split_jets(x, y, ids, limit, valid=8192):
    pool, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=42)
    train, val = train_test_split(pool, test_size=valid, random_state=43)
    if limit < 0 or limit > len(train):
        raise ValueError('Invalid training size')
    train = train[:limit or None]
    scaler = StandardScaler().fit(x[train])
    return [(torch.from_numpy(scaler.transform(x[idx])), torch.from_numpy(y[idx]), ids[idx])
            for idx in (train, val, test)]


def split_mnist(limit):
    from torchvision.datasets import MNIST

    root = HERE.parent / 'mnist/mnist_data'
    for name, digest in MNIST.resources:
        path = root / 'MNIST/raw' / name
        if hashlib.md5(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Wrong MNIST input: {name}')
        if gzip.decompress(path.read_bytes()) != path.with_suffix('').read_bytes():
            raise ValueError(f'Unpacked file mismatch: {name}')
    train, val = train_test_split(np.arange(60000), test_size=5000, random_state=43)
    if not 0 <= limit <= len(train):
        raise ValueError('Invalid MNIST training size')
    full, test = MNIST(root, train=True), MNIST(root, train=False)

    def tensors(dataset, idx, offset=0):
        x = dataset.data[idx].reshape(-1, 784).float().div_(255)
        return x.sub_(.1307).div_(.3081), dataset.targets[idx], idx + offset

    return tensors(full, train[:limit or None]), tensors(full, val), tensors(test, np.arange(10000), 60000)


def config(args):
    name = f'averaging_small_{"inp_bit4_" if args.members == 32 else ""}ensemble_size{args.members}'
    path = HERE / 'averaging_small_final' / name / 'hparams.yml'
    if args.mnist:
        path = HERE.parent / 'mnist/averaging_xs_1/w16_ensemble_size4_smaller_fanin/hparams.yml'
    c = yaml.safe_load(path.read_text())
    c.update(gpu=False, epochs=args.epochs, aggregation=args.aggregation,
             shared_output_bitwidth=args.member_bits, limit=args.limit,
             optimizer='AdamW', betas=[.5, .999], loss='cross_entropy',
             schedule='CosineAnnealingWarmRestarts', period_epochs=100,
             source=str(path.relative_to(HERE.parent if args.mnist else HERE)))
    if args.seed is not None:
        c['seed'] = args.seed
    return c


def build(c):
    random.seed(c['seed'])
    np.random.seed(c['seed'])
    torch.manual_seed(c['seed'])
    if c['input_length'] == 784:
        from mnist.ensemble import AveragingMnistNeqModel
        return AveragingMnistNeqModel(c, c['ensemble_size'])
    return AveragingJetNeqModel(c, c['ensemble_size'])


def logits(model, x):
    # Only the hybrid forward sums member scores after the common output quantizer.
    # Other layouts already return a mean, so dividing again would scale logits by 1/N twice.
    if not (model.shared_input_layer and model.shared_output_layer):
        raise ValueError('Aggregation is defined for hybrid ensembles only')
    scores = model(x)
    if model.model_config['aggregation'] == 'mean':
        return scores / model.num_models
    return scores


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    x, y, _ = data
    scores = torch.cat([logits(model, batch) for batch in x.split(1024)])
    if not torch.isfinite(scores).all():
        raise FloatingPointError('Nonfinite evaluation')
    pred = scores.argmax(1)
    correct = int((pred == y).sum())
    metrics = dict(correct=correct, n=len(y), accuracy=100*correct/len(y),
                   loss=cross_entropy(scores, y).item())
    if model.model_config.get('accuracy_rule') == 'tie_split':
        scale, _ = model.output_quant_layer.output_quant.get_scale_factor_bits()
        factor = model.num_models if model.model_config['aggregation'] == 'mean' else 1
        raw = scores * factor / scale
        codes = raw.round()
        torch.testing.assert_close(raw, codes, atol=1e-4, rtol=0)
        metrics['tie_split_accuracy_pct'] = 100*tie_split_accuracy(codes, y).item()
        metrics['code_ties'] = int(((codes == codes.amax(1, keepdim=True)).sum(1) > 1).sum())
    return metrics, pred.numpy()


def fit(c, train, val, out):
    model = build(c)
    x, y, _ = train
    size = c['batch_size']
    if len(x) % size == 1:
        raise ValueError('BatchNorm needs more than one row in final batch')
    params = model.parameters()
    if c['weight_decay']:
        # Mirror mnist/training_methods.py exclusions.
        decay, exempt = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (exempt if any(k in name for k in ('bn', 'bias', 'learned_value')) else decay).append(p)
        params = [dict(params=decay), dict(params=exempt, weight_decay=0.)]
    optimizer = torch.optim.AdamW(params, lr=c['learning_rate'],
                                  betas=c['betas'], weight_decay=c['weight_decay'])
    steps = (len(x) + size - 1) // size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=steps*c['period_epochs'])
    # Legacy runs use the global RNG. Paired studies isolate batch order from model size.
    generator = None
    if 'shuffle_seed' in c:
        generator = torch.Generator().manual_seed(c['shuffle_seed'])
    criterion = "tie_split_accuracy_pct" if c.get("accuracy_rule") == "tie_split" else "correct"
    best = -1
    start = time.monotonic()
    for epoch in range(1, c['epochs'] + 1):
        model.train()
        total = 0.
        lr_start = optimizer.param_groups[0]['lr']
        order = torch.randperm(len(x), generator=generator)
        for i in order.split(size):
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(logits(model, x[i]), y[i])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}')
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()*len(i)
        metrics, _ = evaluate(model, val)
        row = dict(epoch=epoch, train_loss=total/len(y), validation=metrics,
                   seconds=time.monotonic()-start, lr_start=lr_start,
                   lr_end=optimizer.param_groups[0]['lr'])
        if generator is not None:
            row['permutation_sha256'] = hashlib.sha256(order.numpy().tobytes()).hexdigest()
        with (out/'epochs.jsonl').open('a') as f:
            print(json.dumps(row), file=f)
        print(row, flush=True)
        if metrics[criterion] > best:
            best = metrics[criterion]
            torch.save(dict(weights=model.state_dict(), epoch=epoch, config=json.dumps(c),
                            validation=json.dumps(metrics)), out/'best.pt')
        # best-eNNNN.pt is the checkpoint a run of NNNN epochs would have selected.
        if c.get('snapshot_every') and epoch % c['snapshot_every'] == 0:
            shutil.copyfile(out/'best.pt', out/f'best-e{epoch:04d}.pt')
    return time.monotonic()-start


def restore(out, c, val):
    # Only load locally generated checkpoints from a trusted run.
    checkpoint = torch.load(out/'best.pt', map_location='cpu', weights_only=True)
    model = build(c)
    model.load_state_dict(checkpoint['weights'], strict=True)
    metrics, _ = evaluate(model, val)
    if c != json.loads(checkpoint['config']) or metrics != json.loads(checkpoint['validation']):
        raise ValueError('Checkpoint configuration or validation replay mismatch')
    return model, checkpoint['epoch'], metrics


def check_sources():
    """Recorded commits describe this checkout, so the library must be imported from it too."""
    import logicnets

    root = HERE.parents[1].resolve()
    used = Path(logicnets.__file__).resolve()
    if root / 'src' not in used.parents:
        raise ImportError(f'logicnets imported from {used}, not {root}/src. Set PYTHONPATH=src:... '
                          'or reinstall with pip install -e . from this checkout.')


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--mnist', action='store_true', help='MNIST width 16, requires PYTHONPATH=examples')
    parser.add_argument('--members', type=int, choices=[4, 16, 32], default=4)
    parser.add_argument('--member-bits', type=int, choices=[2, 3], default=2)
    parser.add_argument('--aggregation', choices=['mean', 'sum'], default='mean')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--limit', type=int, default=32768, help='training rows, 0 for all')
    parser.add_argument('--test', action='store_true', help='score frozen best validation model')
    parser.add_argument('--replay', action='store_true', help='verify an existing run')
    parser.add_argument('--allow-v3-rows', action='store_true',
                        help='permit a new JSC run to train on jsc-v3 held-out roles (historical full-pool runs only)')
    args = parser.parse_args()
    if (not args.replay and not args.mnist and not args.allow_v3_rows
            and not 0 < args.limit <= V3_TRAIN_ROWS):
        parser.error(f'--limit must be 1..{V3_TRAIN_ROWS}: larger prefixes, and 0, train on jsc-v3 '
                     'checkpoint, pruning, exploration and reserved rows. Pass --allow-v3-rows to override.')
    if args.mnist and args.members != 4:
        parser.error('Only MNIST size 4 is configured')
    check_sources()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out = args.out
    record = out/'run.json'
    if args.replay:
        info = json.loads(record.read_text())
        c = info['config']
        if info['status'] != 'complete' or args.test != ('test' in info):
            parser.error('Replay requires a complete run and the original test policy')
    else:
        if args.epochs < 1:
            parser.error('Set a positive epoch count')
        c = config(args)
        out.mkdir(parents=True, exist_ok=False)
        info = dict(id=out.name, status='running', config=c, command=shlex.join([sys.executable, *sys.argv]),
                    branch=git('branch', '--show-current'), commit=git('rev-parse', 'HEAD'),
                    dirty=bool(git('status', '--porcelain')), python=sys.version,
                    platform=platform.platform(), device='cpu', threads=torch.get_num_threads(),
                    packages={d.name: d.version for d in metadata.distributions()},
                    dataset='OpenML 42468 v1', md5=MD5, preprocessing='float32, exclude all duplicate X, train-only StandardScaler',
                    split='20% test seed 42, 8192 validation seed 43, then training prefix',
                    selection='first maximum validation correct', checkpoint='best.pt',
                    deviations='OpenML substitute, independent split and budget')
        if args.mnist:
            from torchvision.datasets import MNIST
            info.update(dataset='MNIST IDX', md5=dict(MNIST.resources),
                        preprocessing='flatten 784, /255, normalize .1307/.3081',
                        split='official test (IDs +60000), validation 5000 seed 43, then training prefix',
                        deviations='validation split, budget')
        dump(record, info)
    try:
        data = (split_mnist(c['limit']) if c['input_length'] == 784
                else split_jets(*read_jets(DATA), c['limit']))
        splits = {key: dict(n=len(ids), sha256=hashlib.sha256(ids.tobytes()).hexdigest())
                  for key, (_, _, ids) in zip(['train', 'validation', 'test'], data)}
        train, val, test = data
        if not args.replay:
            info['splits'] = splits
            info['train_seconds'] = fit(c, train, val, out)
        model, epoch, metrics = restore(out, c, val)
        result = dict(best_epoch=epoch, validation=metrics, splits=splits,
                      sha256=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest())
        if args.test:
            result['test'], pred = evaluate(model, test)
            if args.replay:
                with np.load(out/'predictions.npz') as saved:
                    for key, a in zip(('row', 'truth', 'prediction'), (test[2], test[1].numpy(), pred)):
                        np.testing.assert_array_equal(saved[key], a)
            else:
                np.savez_compressed(out/'predictions.npz', row=test[2], truth=test[1].numpy(), prediction=pred)
        if args.replay:
            if any(info[k] != v for k, v in result.items()):
                raise ValueError('Replay mismatch')
        else:
            info.update(result, status='complete')
            dump(record, info)
        print(result)
    except Exception:
        if not args.replay:
            info.update(status='failed', error=traceback.format_exc())
            dump(record, info)
        raise


if __name__ == '__main__':
    main()
