# Reproducing the JSC AmigoLUT baseline

Companion to [AUDIT.md](AUDIT.md) (what is verified), [REPORT.md](REPORT.md)
(status and decisions) and [LEARNING_GUIDE.md](LEARNING_GUIDE.md) (how the code
works). All commands run from the repository root. No command here evaluates a
model on a final test set or a reserve.

## 1. Environment

Tested: Apple M4 Pro (14 cores), macOS 26.6.2, arm64, CPU only, CPython 3.10.20, uv 0.11.24.
Exact versions are in [requirements-lock.txt](requirements-lock.txt).

```bash
uv venv --python 3.10.20 .venv
```

```bash
source .venv/bin/activate
```

```bash
uv pip install torch==1.13.1 torchvision==0.14.1 numpy==1.26.4 scipy==1.15.3 pandas==2.3.3 scikit-learn==1.7.2 PyYAML==6.0.2 tqdm==4.70.1 heapdict==1.0.1 docrep==0.3.2 POT==0.9.5 h5py==3.16.0 setuptools==80.10.2 wheel==0.48.0 packaging==26.4 ninja==1.13.2
```

```bash
uv pip install --no-build-isolation --no-deps 'brevitas @ git+https://github.com/Xilinx/brevitas.git@67be9b58c1c63d3923cac430ade2552d0db67ba5'
```

```bash
uv pip install --no-deps -e .
```

Install Brevitas after torch, with `--no-deps`: its build imports torch, and
unconstrained resolution replaces the pinned torch.

**Every Python command below needs** `PYTHONPATH=src:examples/jet_substructure:examples`.
On this Mac the ready environment is
`~/.codex/worktrees/amigo-baseline/logic-nets/.venv`. Its editable install points
at the worktree's `src/`, so `baseline.py` and `study.py` stop with an
`ImportError` unless `PYTHONPATH` puts this checkout's `src` first.

**Determinism contract.** The scripts fix 4 intra-op threads and
`torch.use_deterministic_algorithms(True)`. With the same machine, thread count
and library build, runs are bitwise identical. That was verified again for this
version, including two runs trained concurrently. Changing the thread count
changes the results (verified). Other machines give statistically similar runs,
not identical ones.

**Clean tree.** `run.json` records `commit` and `dirty`. Formal runs must show
`dirty: false`.

## 2. Datasets

### Primary: CERNBox JSC file (protocol `jsc-cernbox-v1`)

This is the HDF5 file linked from this example's README and from
`calad0i/HGQ-LUT-AE` ("HLF, CERNBox").

```bash
mkdir -p runs && curl -fL https://cernbox.cern.ch/s/jvFd5MoWhGs1l5v/download -o runs/jsc_cernbox.h5
```

```bash
shasum -a 256 runs/jsc_cernbox.h5
```

| Property | Value |
|---|---|
| SHA-256 | `a589f4dc6efd708a75ba423c41154cd085ac6de507c4aedade661de5e53ad78d` |
| MD5 | `3b91f16a1949cb6cf855442867cc26a1` |
| Size | 197,121,108 bytes, HDF5, LZF-compressed, chunks of 482 rows |
| Table | `t_allpar_new`, 986,806 rows, 59 fields (float32; `j_multiplicity` int32) |
| Features | the 16 names in `config/yaml_IP_OP_config.yml`, all present and finite |
| Labels | one-hot `j_g j_q j_w j_z j_t`; every row has exactly one 1; `j_undef` always 0 |
| Classes | 199,261 / 191,568 / 198,110 / 198,227 / 199,640 |
| Duplicates | none: 0 repeated (16 features + labels) rows and 0 repeated feature vectors |

`/download` on `cernbox.cern.ch/s/…` returned 200. The `index.php/s/…/download`
form returned 401 on 2026-12-21. `baseline.read_cernbox` re-checks the SHA-256
on every load and returns only the requested rows. The file is git-ignored under
`runs/`.

**Archived preprocessing.** The original `dataset.py` drops duplicates (there are
none), then calls `train_test_split(test_size=0.2, random_state=42)`. On this file
it gives 789,444 training and **197,362** test rows. Every archived JSC accuracy
is an exact multiple of 1/197,362 (e.g. S32: 146,876 / 197,362 = 74.4196%). Since
there are no duplicates, the original's test rows are exactly
`train_test_split(np.arange(986806), test_size=.2, random_state=42)[1]`. Their
scaled features and labels match the original `JetSubstructureDataset(split='test')`
bit for bit.

### Fallback: OpenML 42468 v1 (protocol `jsc-v3`)

```bash
curl -fLsS https://www.openml.org/data/v1/download/21854360/hls4ml_lhc_jets_hlf.arff -o runs/jets.arff
```

MD5 `b0cade1d843feb6199c746918453c378`, 830,000 rows. Use it for smoke tests and
as a documented fallback only. It is **a different jet sample**, not a subset of
CERNBox:

- 0 of its 830,000 float32 feature vectors occur in CERNBox.
- Its nearest-neighbour distances to CERNBox equal CERNBox's own nearest-neighbour distances.
- Its means shift by up to 0.23 SD (`j_zlogz`) and 0.16 SD (`j_multiplicity`).

Its accuracies are not comparable with Table 4.

## 3. Data roles

### `jsc-cernbox-v1` (`study.indices('cernbox')`, `evidence/jsc-cernbox-v1.json`)

The final test is the authors' seed-42 20% split. The 789,444-row pool is
permuted with `RandomState(43)` and cut in this order:

| Role | Rows | Use | Read by `study.py`? |
|---|---:|---|---|
| checkpoint | 32,768 | pick the epoch (validation) | yes |
| pruning | 32,768 | rank members, freeze subset choices | yes |
| explore | 32,768 | measure frozen choices once | yes |
| reserve | 65,536 | independent check, see AUDIT 16 | **no** (refused) |
| train | 625,604 | fit scaler, weights, quantizer scales, BN | yes |
| final_test | 197,362 | authors' test split; one final evaluation | **no** (refused) |

`partitions()` raises if a requested row is in the final test or the reserve.
Smoke mode uses the first 5,120 training rows (2,048 / 1,024 / 1,024 / 1,024).

### `jsc-v3` (OpenML)

Unchanged from the previous audit: train 524,288, checkpoint 32,768,
pruning 16,384, explore 16,384, with the old 166,000 test, 8,192 validation and
65,984 reserved rows excluded (`evidence/jsc-v3.json`).

## 4. Model and recipes

Architecture: NeuraLUT-XS members, unchanged from Table 3 and the archived YAML
(`averaging_small_final/averaging_small_ensemble_size4/hparams.yml`). The XS4,
XS8 and XS16 YAMLs differ only in `ensemble_size`. Every size is built from the
XS4 file with `ensemble_size = N`, so for a given seed member *i* starts
identically at every N. Only the shared routing layer, whose shape depends on N,
differs.

| Stage | Shape | Quantization |
|---|---|---|
| Shared input | 16 → 16·N | BN, **6-bit** signed HardTanh, learned fan-in-1 routing |
| Member layer 1 | 16 → 64 | member input 2-bit, fan-in 3, residual MLP width 16, BN, **2-bit** ReLU |
| Member layer 2 | 64 → 5 | fan-in 3, BN, member output **3-bit** (primary) or 2-bit (ablation) |
| Shared output | 5·N → 5·N | diagonal map, BN, common **2-bit** HardTanh, one learned scale |
| Combine | N × 5 → 5 | **sum** (primary) or mean (ablation), in training and evaluation |

Trainable parameters: XS1 49,237; XS4 197,143; XS8 395,051; XS16 793,267.
Training: AdamW, learning rate 1e-3, betas (0.5, 0.999), weight decay 0, batch
1,024, `CosineAnnealingWarmRestarts` stepped per batch with a 100-epoch period,
shuffle generator seeded with seed + 10,000 (so batch order matches across sizes).

A root's recipe is fixed by `study.py prepare` and stored in `ROOT/recipe.json`.
Later stages read it back and refuse recipe options. A root therefore holds
exactly one dataset and recipe. `train` refuses an existing run directory, and
member caches are keyed by checkpoint hash, config and row hashes.

| Recipe key | Primary default | Meaning |
|---|---|---|
| `--dataset` | `cernbox` | `cernbox` or `openml` |
| `--aggregation` | `sum` | loss and prediction on the sum, or the mean, of member scores |
| `--member-bits` | `3` | member output precision (`shared_output_bitwidth`); the common output stays 2-bit |
| `--epochs` | `100` | training epochs (smoke always uses 20) |
| `--snapshot-every` | `0` | keep `best-eNNNN.pt` every NNNN epochs; 0 disables |
| `--sizes` | `1 4 8 16` | ensemble sizes in the plan |
| `--seeds` | `1101 1102 1103` | seeds in the plan |

## 5. Commands

Set this once per shell:

```bash
export PYTHONPATH=src:examples/jet_substructure:examples
```

### Tests (under a minute; no model sees real data)

```bash
PYTHONPATH=src:examples/jet_substructure:examples:examples/hgcal_autoencoder python -m unittest test_baseline test_members test_study test_verify test_emd.TransportTests.test_known_transport
```

Expected: `Ran 43 tests … OK (skipped=3)`. One skip needs the pilot checkpoint
`runs/xs4-8766/best.pt`. The other two parse all 830,000 OpenML rows, pilot test
included, and run only with `LOGICNETS_READ_ALL_ROWS=1`. `test_cernbox_reader`
runs only when `runs/jsc_cernbox.h5` exists.

### Smoke pipeline (about 1 minute; reads 5,120 training rows)

```bash
python examples/jet_substructure/study.py prepare --root runs/smoke-cernbox && cmp runs/smoke-cernbox/manifest.json evidence/jsc-cernbox-v1.json
```

```bash
for n in 1 4 8 16; do for s in train select explore; do python examples/jet_substructure/study.py $s --root runs/smoke-cernbox --members $n --seed 1101 --smoke || break 2; done; done
```

```bash
python evidence/verify_smoke.py runs/smoke-cernbox
```

`--smoke` must appear on every stage; without it the full recipe runs. Expected
on this machine (commit `f842964f`, 4 threads, `snapshot_every` 0):

| Run | Best epoch | Checkpoint tie-split % | Correct / 1,024 | `best.pt` SHA-256 | Frozen reference |
|---|---:|---:|---:|---|---|
| smoke-xs1-1101 | 20 | 45.4818 | 418 | `b34dcf87a48f4093131ae2aecc7fd3b72bc8c8ded8963f4c3bfae46157f6a6d1` | [0] |
| smoke-xs4-1101 | 20 | 32.3177 | 376 | `5f5898299d29d5d82bcaf2d2d260e71884f65ce5a4f57627282cabbf20ce39f5` | [2, 3] |
| smoke-xs8-1101 | 20 | 36.4600 | 385 | `a2f3191ea33fd70d4dfe11f9a60bb6d2eccf2e2488db0bbd97739e7c8ee0c697` | [0, 1, 2, 7] |
| smoke-xs16-1101 | 19 | 23.3350 | 266 | `ab8fcb8b32cb7446a49a90f63bbf376eb6600dc8dfdc7d193611cdaf87c941a5` | [5, 8, 11, 14] |

The hash covers the stored config. Any recipe change, including
`--snapshot-every`, changes it even when the weights are identical. Smoke
accuracy means nothing as a result: 40 updates on 2,048 rows.

The OpenML mean/2-bit ablation (`prepare --dataset openml --aggregation mean
--member-bits 2`) reproduces the previous audit's smoke epochs, accuracies and
references exactly (XS4 18 / 40.9196 / [0, 2]; XS8 20 / 46.2321 / [2, 3, 5, 7];
XS16 19 / 50.2279 / [4, 8, 10, 11]). Only the checkpoint hashes changed, because
the config now records the dataset and recipe.

LUT agreement on a smoke checkpoint: `python examples/jet_substructure/check_luts.py runs/smoke-cernbox/smoke-xs4-1101/best.pt`
must print `argmax_disagreements` 0 and `matched_neuron_cases` 64.

### Step 1: XS4 convergence experiment (about 8 hours)

```bash
python examples/jet_substructure/study.py prepare --root runs/cernbox-xs4-e1000 --epochs 1000 --snapshot-every 100 --sizes 4 --seeds 1101
```

```bash
caffeinate -i python examples/jet_substructure/study.py train --root runs/cernbox-xs4-e1000 --members 4 --seed 1101 > runs/cernbox-xs4-e1000.log 2>&1
```

```bash
python examples/jet_substructure/convergence.py runs/cernbox-xs4-e1000/xs4-1101
```

This is the archived budget: 1,000 epochs, which is 10 cosine cycles of 100
epochs. Because the schedule and batch order do not depend on the total epoch
count, the first 100 epochs are exactly a 100-epoch run (tested), and
`best-e0100.pt` is the checkpoint a 100-epoch run would select. One run
therefore answers "is 100 enough?" and "does more help?". `epochs.jsonl` records,
per epoch: training loss, checkpoint-role loss, accuracy and tie-split accuracy,
start and end learning rate, elapsed seconds and the batch-order hash.
`convergence.py` prints one row per cycle. Do not run `select` or `explore` in
this root.

**Budget rule: a proposal to fix before looking.** Use the smallest budget B in
{100, 200, …, 1000} whose best checkpoint accuracy is within one binomial
standard error (about 0.25 pp at 32,768 rows) of the 1,000-epoch best, provided
the checkpoint loss is no longer falling at B. Two caveats: the best of more
evaluations is optimistically biased, which favours longer budgets, and this is
one seed on the validation role. AUDIT §4 lists the rule as a decision.

### Step 2: baseline matrix (100 epochs: about 16 hours serially)

```bash
python examples/jet_substructure/study.py prepare --root runs/cernbox-sum3-e100
```

```bash
for seed in 1101 1102 1103; do for n in 1 4 8 16; do caffeinate -i python examples/jet_substructure/study.py train --root runs/cernbox-sum3-e100 --members $n --seed $seed > runs/cernbox-sum3-e100/train-xs$n-$seed.log 2>&1 || break 2; done; done
```

If Step 1 selects a longer budget B, prepare a new root instead, e.g.
`--root runs/cernbox-sum3-e300 --epochs 300`, never reuse this one. Selection and
exploration come only after every run in the plan has trained, and exploration
only after every selection is frozen:

```bash
for seed in 1101 1102 1103; do for n in 1 4 8 16; do python examples/jet_substructure/study.py select --root runs/cernbox-sum3-e100 --members $n --seed $seed || break 2; done; done
```

```bash
for seed in 1101 1102 1103; do for n in 1 4 8 16; do python examples/jet_substructure/study.py explore --root runs/cernbox-sum3-e100 --members $n --seed $seed || break 2; done; done
```

**Running in parallel.** Each run uses 4 threads. Two concurrent smoke runs gave
bitwise-identical results to serial runs, so up to three concurrent runs on this
14-core machine should be safe. The speed-up is not measured, because the runs
share memory bandwidth. Start each in its own terminal with a different
`--members`/`--seed`.

### Estimated runtimes (this Mac, 4 threads)

Basis: a pilot XS4 run measured 28.9 s per epoch on 655,808 OpenML rows. Size
ratios come from the smoke runs (XS1 0.33×, XS8 1.9×, XS16 3.8× XS4) and the
pilot (XS16 3.6×). Treat these as ±30%.

| Run | s / epoch | 100 epochs | 1,000 epochs |
|---|---:|---:|---:|
| XS1 | ~10 | ~16 min | ~2.7 h |
| XS4 | ~28 | ~46 min | ~7.7 h |
| XS8 | ~53 | ~1.5 h | ~15 h |
| XS16 | ~105 | ~2.9 h | ~29 h |
| Matrix, 12 runs | | ~16 h | ~160 h |

`run.json` records measured wall and CPU time per run, so replace these
estimates once Step 1 finishes.

### Ablations (only after the primary matrix)

```bash
python examples/jet_substructure/study.py prepare --root runs/cernbox-mean2-e100 --aggregation mean --member-bits 2
```

`--aggregation mean --member-bits 3` and `--aggregation sum --member-bits 2`
separate the two factors. `--dataset openml` gives the OpenML fallback.

## 6. Recipes: paper, archived code, this study

| Aspect | Paper text | Archived code | This study (primary) |
|---|---|---|---|
| Data | FastML JSC, file unspecified | CERNBox HDF5, 20% test (seed 42) | same file, roles above |
| Validation | not stated | training set reused (`train.py:55`) | separate 32,768-row checkpoint role |
| Checkpoint | not stated | best **test** accuracy (`training_methods.py:155`) | first maximum checkpoint tie-split accuracy |
| Member output bits | 2 (Table 3) | 3 (`6eb97d51`, XS4 YAML `5a27e894`) | 3 (2 as ablation) |
| Loss input | averaged outputs (§2.1) | sum of members (`6eb97d51`) | sum (mean as ablation) |
| Epochs | not stated | 1,000 | 100, pending Step 1 |
| Training rows | not stated | all 789,444 pool rows | 625,604 |
| Seeds | not stated | 8766 (XS), 8767 (S32) | 1101–1103 |

The archived accuracies were selected on their test set and are therefore
optimistic maxima. A run here selects on the checkpoint role and is never
scored on the final test by `study.py`.

## 7. Remaining uncertainties and blockers

1. **Dataset identity is strongly supported, not proven** (AUDIT 1b). The test-split size and archived denominators match, but there is no published checksum.
2. **Final evaluation is not implemented.** `study.py` deliberately cannot read `final_test` or `reserve`. A separate, once-only evaluation step must be written and agreed before use.
3. **Budget open** until Step 1.
4. **Convergence across seeds.** One seed sets the budget for all.
5. **No hardware path.** Verilog emission is incomplete, and there is no Vivado.
6. **Single machine.** Bitwise results are tied to 4 threads on this Mac.
