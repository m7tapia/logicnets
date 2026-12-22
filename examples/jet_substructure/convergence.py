"""Summarize a training run per learning-rate cycle to choose the epoch budget.

    python examples/jet_substructure/convergence.py runs/cernbox-xs4-e1000/xs4-1101

Reads only epochs.jsonl (checkpoint-role metrics). With CosineAnnealingWarmRestarts the
learning rate restarts every period_epochs, so each row covers one full cosine cycle.
'best' is what first-maximum selection would have kept had training stopped there,
which is exactly the best-eNNNN.pt snapshot.
"""
import argparse
import json
import math
from pathlib import Path


def summarize(run):
    rows = [json.loads(line) for line in (run/'epochs.jsonl').read_text().splitlines()]
    c = json.loads((run/'run.json').read_text())['config']
    period, n = c['period_epochs'], rows[0]['validation']['n']
    if len(rows) < period:  # smoke runs end inside the first cycle
        period = c.get('snapshot_every') or len(rows)
    out, best = [], None
    for stop in range(period, len(rows) + 1, period):
        window = rows[stop - period:stop]
        for r in window:
            if best is None or r['validation']['tie_split_accuracy_pct'] > best['validation']['tie_split_accuracy_pct']:
                best = r
        acc = best['validation']['tie_split_accuracy_pct']
        out.append(dict(
            stop=stop, best_epoch=best['epoch'], best_acc=acc,
            # Binomial standard error of an accuracy measured on n checkpoint rows.
            se=100*math.sqrt(acc/100*(1-acc/100)/n),
            best_loss=best['validation']['loss'],
            cycle_max_acc=max(r['validation']['tie_split_accuracy_pct'] for r in window),
            end_val_loss=window[-1]['validation']['loss'], end_train_loss=window[-1]['train_loss'],
            lr_min=min(r.get('lr_end', math.nan) for r in window), hours=window[-1]['seconds']/3600))
    return out, n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    table, n = summarize(args.run)
    print(f'checkpoint rows: {n}')
    print(' stop  best@  best acc%  ±SE   best loss  cycle max%  end val loss  end train loss  lr min    hours')
    for r in table:
        print(f"{r['stop']:5d} {r['best_epoch']:6d} {r['best_acc']:9.3f} {r['se']:5.2f} {r['best_loss']:10.4f}"
              f" {r['cycle_max_acc']:11.3f} {r['end_val_loss']:13.4f} {r['end_train_loss']:15.4f}"
              f" {r['lr_min']:8.1e} {r['hours']:7.2f}")
    if len(table) > 1:
        gain = table[-1]['best_acc'] - table[0]['best_acc']
        print(f"\nbest after {table[-1]['stop']} minus best after {table[0]['stop']} epochs: {gain:+.3f} pp "
              f"(one SE at the first budget: {table[0]['se']:.3f} pp)")


if __name__ == '__main__':
    main()
