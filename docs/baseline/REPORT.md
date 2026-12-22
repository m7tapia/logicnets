# Baseline status report · 2026-12-21

Branch `vincent/baseline-reproduction`, which descends from the original NeuraLUT
ensemble commit `3eaeb444`. Details and evidence are in [AUDIT.md](AUDIT.md);
commands are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Verified

| Claim | How |
|---|---|
| The CERNBox file is downloadable and intact | `cernbox.cern.ch/s/jvFd5MoWhGs1l5v/download` → 197,121,108-byte HDF5, SHA-256 `a589f4dc…ad78d`. 986,806 rows, the 16 configured features plus 5 one-hot labels, all finite, no duplicates. |
| It reproduces the authors' test split | The unmodified `dataset.py` gives 789,444 / 197,362. Its test rows equal the seed-42 split positions bit for bit. Every archived JSC accuracy is a multiple of 1/197,362. |
| OpenML is a different jet sample | No shared feature vector. Nearest-neighbour distances between the files equal those within CERNBox. Means shift by up to 0.23 SD. |
| Archived recipe provenance | `6eb97d51` added summation and the member bit-width override; `5a27e894` added the XS4 config. S32's archived 74.4196% (3-bit members, sum) matches the paper's 74.4. |
| Recipe options work end to end | Summed or mean aggregation with 3- or 2-bit members agree exactly across training logits, `model(x)`, sliced subsets and cached member scores. Member codes are 3-bit and common codes 2-bit. |
| Data separation | Train-only scaling. Checkpoint, pruning and explore roles are disjoint. The final test and reserve are refused by `partitions()` and never read by `study.py`. Hashes are in `evidence/jsc-cernbox-v1.json`. |
| Paired initialization | Member *i* starts identically for N = 1, 4, 8 and 16 at a given seed, and batch order is identical across sizes. |
| Repeatability | Smoke XS1/4/8/16 passes the independent verifier. A clean-tree rerun, partly concurrent, gives bitwise-identical weights and caches. The OpenML mean/2-bit ablation reproduces the earlier smoke results exactly. |
| Result isolation | One recipe per root, set at `prepare` and enforced afterwards. A run directory is never overwritten. Caches are keyed on checkpoint, config and rows and refuse another recipe (tested). |
| Tests | 43 run, OK, 3 skipped: the pilot checkpoint, plus two opt-in full-file reads. |

## Uncertain

- **Dataset identity** is strongly supported but not proven: there is no published checksum.
- **Training budget.** 100 epochs (one cosine cycle) versus the archived 1,000 has not been measured. The XS4 convergence run is prepared but not run.
- **Final evaluation set.** The authors' test split was used for *their* checkpoint selection, and the reserve was in *their* training data. Neither is a new sample. No final-evaluation code exists yet, on purpose.
- **Training-set size.** The study trains on 625,604 rows, not the authors' 789,444, so absolute accuracies may sit slightly below Table 4.
- **Hardware.** Verilog emission is incomplete and Vivado is unavailable, so LUT counts and Fmax are not checked.
- **Runtimes** are extrapolated from a pilot (±30%).

## Decisions

Taken as instructed: CERNBox primary, OpenML smoke/fallback; primary recipe of
sum, 3-bit members, 2-bit common output and NeuraLUT-XS; mean and 2-bit as
ablations; matrix of N ∈ {1, 4, 8, 16} × seeds 1101–1103 with paired initialization.

Taken by me, open to revision:

- **Roles.** The CERNBox roles are checkpoint, pruning and explore at 32,768 each, plus a 65,536-row reserve; train is the remaining 625,604.
- **Size 1.** N = 1 uses the hybrid form, so it shares the 6-bit input and common output with the ensembles, and its member starts identical to member 0 of every larger size.
- **Snapshots.** A 1,000-epoch run keeps a snapshot every 100 epochs instead of separate runs at each budget.
- **Test opt-in.** Two legacy tests that read the whole OpenML file now need `LOGICNETS_READ_ALL_ROWS=1`.

Yours to make:

1. The budget rule, before looking at the convergence run.
2. The final evaluation set or sets.
3. Whether 625,604 training rows is acceptable.

## What to run

1. Convergence (~8 h): REPRODUCIBILITY §5, Step 1.
2. Fix the budget with the agreed rule.
3. Baseline matrix: ~16 h serially at 100 epochs, more at longer budgets. REPRODUCIBILITY §5, Step 2.

No pruning methods were added.
