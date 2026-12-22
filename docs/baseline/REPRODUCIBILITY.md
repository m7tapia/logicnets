# Reproducing the JSC AmigoLUT baseline

Companion to [AUDIT.md](AUDIT.md) (what is verified) and
[LEARNING_GUIDE.md](LEARNING_GUIDE.md) (how the code works). All commands run
from the repository root. Nothing here evaluates the reserved rows or the
exposed pilot test set.

## 1. Environment

Tested: Apple M4 Pro, macOS 26.6.2, arm64, CPU only, CPython 3.10.20, uv 0.11.24.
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
unconstrained resolution replaces the pinned torch. The Docker files pin the
same torch and Brevitas commit but use Python 3.8. They were not used here.

**Every Python command below needs** `PYTHONPATH=src:examples/jet_substructure:examples`.
On this Mac the only ready environment is the Codex worktree's
`~/.codex/worktrees/amigo-baseline/logic-nets/.venv`. Its editable install points
at the *worktree's* `src/`. `baseline.py` and `study.py` now stop with an
`ImportError` if `logicnets` does not come from the checkout you run them in.

**Determinism contract.** The scripts fix 4 intra-op threads and
`torch.use_deterministic_algorithms(True)`. With the same machine, thread count
and library build, runs are byte-identical (verified). Changing the thread
count changes results (verified). Other machines, BLAS builds or GPUs give
statistically similar but not identical runs (not tested).

**Clean tree.** `run.json` records `commit` and `dirty`. The untracked
`output/` folder currently makes every run dirty. Commit, ignore or move it
before formal runs.

## 2. Dataset

Substitute source: OpenML 42468 v1, "hls4ml_lhc_jets_hlf" (CC BY, Zenodo
10.5281/zenodo.3602260). The paper's original file is unavailable, and its test
set had 197,362 rows rather than OpenML's 166,000 (AUDIT 1b).

```bash
mkdir -p runs && curl -fLsS https://www.openml.org/data/v1/download/21854360/hls4ml_lhc_jets_hlf.arff -o runs/jets.arff
```

```bash
md5 -q runs/jets.arff
```

Expected: `b0cade1d843feb6199c746918453c378` (on Linux, `md5sum`). The readers
re-check this on every load. On this Mac, `runs/jets.arff` in this checkout is a
symlink to the worktree copy. `runs/` is git-ignored.

Preprocessing (`baseline.read_jets`, `study.partitions`):

- 16 features in the order of `config/yaml_IP_OP_config.yml`, parsed as float32.
- Labels g, q, w, z, t map to 0–4.
- The full-file reader drops every repeated feature vector; OpenML has none. The row reader rejects duplicates among the requested rows.
- A StandardScaler is fit on **training rows only** and applied to the other roles.

### Data roles (protocol jsc-v3)

Row IDs are zero-based ARFF data rows. The pilot test set is
`RandomState(42).permutation(830000)[:166000]`. The pilot validation set is the
first 8,192 rows of the remaining 664,000 under `RandomState(43)`. The rest, in
that order, forms the development permutation:

| Role | Development positions | Rows | Use |
|---|---|---:|---|
| train | [0, 524288) | 524,288 | fit scaler, weights, quantizer scales, BN |
| checkpoint | [524288, 557056) | 32,768 | pick the epoch |
| pruning | [557056, 573440) | 16,384 | rank members and freeze subset choices |
| explore | [573440, 589824) | 16,384 | measure frozen choices only |
| reserved | [589824, 655808) | 65,984 | untouched; no code path reads it |

The hashes are in `evidence/jsc-v3.json`. Smoke mode uses the first 5,120 training
positions, split 2,048 / 1,024 / 1,024 / 1,024.

## 3. Model

Each member follows Table 3, AmigoLUT-NeuraLUT-XS, with config
`examples/jet_substructure/averaging_small_final/averaging_small_ensemble_size{4,8,16}/hparams.yml`
and the study overrides:

| Stage | Shape | Quantization | Code |
|---|---|---|---|
| Shared input | 16 → 16·N | BN, bias −0.25, **6-bit** signed HardTanh. A learned fan-in-1 diagonal-block route copies each feature once per member. | `ensemble.py:65–89` |
| Member layer 1 | 16 → 64 | member input 2-bit, fan-in 3, per-neuron residual MLP of width 16, BN, **2-bit** ReLU | `models.py:42–63`, `nn.py:644` |
| Member layer 2 | 64 → 5 | fan-in 3, BN, member output **2-bit** HardTanh (archived YAML: 3), learned post-bias | `models.py:64–95` |
| Shared output | 5·N → 5·N | diagonal fan-in-1 map, BN, common **2-bit** HardTanh with one learned scale | `ensemble.py:91–120` |
| Combine | N × 5 → 5 | sum over members; the study divides by N | `ensemble.py:126–138`, `baseline.py:135` |

Trainable parameters: XS4 197,143; XS8 395,051; XS16 793,267.
Optimizer: AdamW, learning rate 1e-3, betas (0.5, 0.999), weight decay 0, batch 1,024.
`CosineAnnealingWarmRestarts` stepped per batch with a 100-epoch period. 100 epochs
(51,200 updates on the full training role). Seeds 1101–1103. The shuffle generator uses seed + 10,000.

## 4. Commands

### Tests (no dataset access; under a minute)

```bash
PYTHONPATH=src:examples/jet_substructure:examples:examples/hgcal_autoencoder python -m unittest test_baseline.NetworkTests test_baseline.DataTests.test_split_and_scaling test_baseline.DataTests.test_mnist test_baseline.DataTests.test_larger_jets test_baseline.DataTests.test_compact_training_prefix_stays_inside_v3_training_role test_baseline.DataTests.test_cli_refuses_v3_held_out_rows test_baseline.DataTests.test_library_must_come_from_this_checkout test_members test_study test_verify test_emd.TransportTests.test_known_transport
```

Expected: `Ran 32 tests … OK (skipped=1)`. The skip needs `runs/xs4-8766/best.pt`.
Do not run `test_real_input_and_splits` or `test_validation_only_cli`: they parse
all 830,000 rows, test rows included.

### Smoke pipeline (about 1 minute; reads 5,120 training rows)

```bash
export PYTHONPATH=src:examples/jet_substructure:examples ROOT=runs/practice-01
```

```bash
python examples/jet_substructure/study.py prepare --root $ROOT && cmp $ROOT/manifest.json evidence/jsc-v3.json
```

```bash
for s in train select explore; do python examples/jet_substructure/study.py $s --root $ROOT --members 4 --seed 1101 --smoke || break; done
```

```bash
python evidence/verify_smoke.py $ROOT
```

Repeat the loop with `--members 8` and `--members 16` to check that batch order
matches across sizes. `--smoke` must appear on **every** stage; without it the
full recipe runs.

### Expected smoke outputs (this machine, 4 threads)

| Run | Best epoch | Checkpoint tie-split % | Correct / 1,024 | `best.pt` SHA-256 | Frozen reference |
|---|---:|---:|---:|---|---|
| smoke-xs4-1101 | 18 | 40.9196 | 402 | `a2ac017fe9a2bde2755282b1a1cd2fcd3d6eea0ff655707d052e4f0d310ad2f4` | [0, 2] |
| smoke-xs8-1101 | 20 | 46.2321 | 472 | `d7aa8758beedf5ea6b47767e9836b3c1bfd164c4865fb0aaaf3ff1021ff2e5ad` | [2, 3, 5, 7] |
| smoke-xs16-1101 | 19 | 50.2279 | 536 | `3c459d51ee35ed754646640a9571713d601646624a867b86ea0bf06d12c8ca27` | [4, 8, 10, 11] |

A different hash on another machine is not itself a failure. A different hash
on this machine with the same environment is. The independent verifier must pass
everywhere. Smoke accuracy is meaningless as a result: 40 updates on 2,048 rows.

### LUT agreement (synthetic inputs only)

```bash
python examples/jet_substructure/check_luts.py $ROOT/smoke-xs4-1101/best.pt
```

Expect three JSON lines with `argmax_disagreements` 0 and `matched_neuron_cases` 64.

### Formal runs: not yet approved

After the decisions in AUDIT §4, each cell is one command, run serially:

```bash
python examples/jet_substructure/study.py train --root runs/jsc-v3 --members 4 --seed 1101
```

Then `select`, and only after every planned run is selected, `explore`.
Measured speed: XS4 takes about 30 s per epoch on the full training role (*reported*),
so 100 epochs is about 1 hour; XS16 is about 4 times that.

## 5. Recipes: faithful versus corrected

| Aspect | Paper text | Archived code (faithful to the repo) | Corrected methodology (`study.py`) |
|---|---|---|---|
| Data | FastML JSC, file unspecified | CERN `.z`/HDF5, 20% test (seed 42), dedup on features and labels | OpenML 42468, the role table above |
| Validation | not stated | training set reused (`train.py:55`) | separate 32,768-row checkpoint role |
| Checkpoint | not stated | best **test** accuracy (`training_methods.py:155`) | first maximum checkpoint tie-split accuracy |
| Member output bits | 2 (Table 3) | 3 (`shared_output_bitwidth`) | 2 |
| Loss input | averaged outputs (§2.1) | sum of members | mean (sum / N) |
| Epochs | not stated | 1,000 | 100 |
| Seeds | not stated | 8766 (XS), 8767 (S32) | 1101–1103, separate shuffle seed |
| Hardware | Vivado 2020.2, xcvu9p-flgb2104-2-i, out-of-context | same intent | not run |

The archived-code recipe on the substitute data, with validation selection, is reachable as:

```bash
python examples/jet_substructure/baseline.py runs/<new-id> --member-bits 3 --aggregation sum --epochs 1000 --limit 524288
```

Its test-selection step is deliberately not reproduced. Training on more than
524,288 rows (the original used the whole pool) requires `--allow-v3-rows` and
would contaminate the reserved rows for every later study.

## 6. Remaining uncertainties and blockers

1. **Original dataset unavailable** (197,362-row test set). Accuracy comparisons with Table 4 are indirect.
2. **No paper training recipe.** Epochs, optimizer, learning rate, seeds and selection come from repository YAML and code, not the paper.
3. **Convergence unknown** at 100 epochs on 524,288 rows.
4. **Bit width and loss scaling** differ between paper text and archived code.
5. **No independent final test.** The old test is reused; the reserved rows are i.i.d. from the same pool, and there are no event IDs.
6. **No N = 1 baselines.** NeuraLUT-XS single-model and LogicNet-S are missing.
7. **No hardware path.** Verilog emission is incomplete, and there is no Verilator or Vivado. LUT, latency and Fmax in Table 4 cannot be checked.
8. **Single machine.** Bitwise results are tied to 4 threads on this Mac.
