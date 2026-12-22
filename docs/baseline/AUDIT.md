# AmigoLUT baseline audit · 2026-12-21

Scope: the JSC NeuraLUT-XS hybrid ensemble on branch `vincent/baseline-reproduction`
(audited at `88981314`, then changed as described in §3). This audit re-checks
the Codex pilot of 2026-12-14/15, whose local notes (`REPRODUCTION.md`,
`STUDY.md`, `TRAINING.md`, `PROGRESS.md`) live only in the worktree
`~/.codex/worktrees/amigo-baseline/logic-nets` and are git-ignored here.

**Rule of evidence.** *Verified* means I re-ran or re-derived it in this session
and give the command or source. Anything I only read in earlier notes is
labelled *reported*. Software checks establish that code does what it claims;
none of them establishes that the paper's numbers are reproduced.

Primary source: the author copy of Weng et al., *Greater than the Sum of its
LUTs*, FPGA '25 (`kastner.ucsd.edu/.../fpga25-amigoLUT.pdf`, SHA-256
`6e65e4cd…5c63a05`), read in full for this audit. No arXiv version exists.

## 1. Status table

Status key: **Verified**, the claim holds and I checked it. **Incorrect**, a defect
(fixed here, or preserved because it is original code). **Unresolved**, missing
evidence or tooling. **Decision**, a scientific choice the team must make.

| # | Issue | Status | Evidence and consequence |
|---|---|---|---|
| 1a | Dataset file integrity | **Verified** | `runs/jets.arff` MD5 `b0cade1d…c378` equals OpenML's published checksum for dataset 42468 v1 (file 21854360). 830,000 data rows, no blank or comment lines, so row-number parsing is sound. |
| 1b | Same data as the paper | **Incorrect / Decision** | All 13 archived JSC `*_accuracy.txt` files are exact multiples of 1/197,362 and none of 1/166,000. The authors' test set therefore had 197,362 rows, while OpenML yields 166,000. The authors used a different file or preprocessing. The paper cites only the FastML benchmark paper [12], with no file or split. The original CERNBox link returned 401 (*reported*). The substitution must be approved explicitly. |
| 1c | Duplicate rows across roles | **Verified** (development rows) | `read_jets(rows=all 589,824 v3 development IDs)` raises on any repeated float32 vector, and none were found. The earlier report of no duplicates across all 830,000 rows was *not* re-run, because that would read test rows. OpenML has no event IDs, so correlated jets from one collision cannot be grouped. |
| 2a | Split separation in `study.py` (v3) | **Verified** | `evidence/verify_smoke.py` rebuilds all four roles from the raw permutations (seed 42 for test, seed 43 for validation), checks them against the committed hashes in `evidence/jsc-v3.json` and checks them disjoint from the pilot test, the pilot validation and 65,984 reserved rows. The scaler is fit on training rows only. |
| 2b | Separation in the original code | **Incorrect** (preserved) | `train.py:55` uses the training split as "validation". `training_methods.py:155` saves `best_accuracy.pth` at the best **test** accuracy. Kept unchanged as the faithful original; `baseline.py` and `study.py` bypass it. |
| 3 | Previously exposed test data | **Verified exposure** | The pilot scored the old 166,000-row test set for six runs, plus one earlier dirty run (*reported*, `runs.csv`), after choosing checkpoints on the old 8,192 validation rows. Run `xs4-full` trained on **all** old training rows, including every v3 role and the reserved tail. v3 excludes old test and validation; the reserved rows have never been *evaluated*. **Fixed:** new `baseline.py` runs now refuse `--limit 0` or more than 524,288 rows (`--allow-v3-rows` to override). |
| 4a | Checkpoint selection, v3 | **Verified** | The first epoch with maximum checkpoint-role tie-split accuracy is selected. The independent verifier re-derives the epoch from `epochs.jsonl`, matches `best.pt`, and recomputes the checkpoint metrics from the weights. |
| 4b | Selection criterion and budget | **Decision** | Accuracy versus loss, first maximum versus last epoch, and 100 versus 1,000 epochs (archived YAML) are all unconfirmed by the paper, which states no training hyperparameters at all. |
| 5 | Summed versus averaged logits | **Verified discrepancy / Decision** | Archived code trains cross-entropy on the **sum** of member scores (`ensemble.py:134`). Paper §2.1 says it backpropagates the **averaged** outputs, and hardware sums. `study.py` divides by N, which gives the same argmax but changes the loss temperature and the gradients. **Fixed (latent):** `baseline.logits` now refuses non-hybrid models, whose forward already averages and would otherwise be divided by N twice. |
| 6 | Output bit widths | **Verified discrepancy / Decision** | Table 3 gives NeuraLUT-XS layer bit widths `2, 2`, so members output 2 bits. The archived YAML sets `shared_output_bitwidth: 3`, which (despite its name) overrides the **member's** last layer (`models.py:67`), while the common output quantizer reads `output_bitwidth: 2` (`ensemble.py:95`). The study uses 2/2. Everything else matches Table 3: shared 6-bit input, 2-bit member input, fan-in 3, layers 64/5, width 16, and 4-bit input for NeuraLUT-S. |
| 7a | Seeds and determinism | **Verified** | Two independent smoke pipelines (train, select, explore) produced byte-identical `best.pt` and member caches, and identical epoch metrics and reports apart from time and command. |
| 7b | Thread dependence | **Verified constraint** | Retraining the same smoke run with 1 or 2 intra-op threads instead of 4 changes the checkpoint bytes. Bitwise replay therefore needs the same thread count (fixed at 4 in the scripts), machine and library build. Cross-machine replication is statistical, not bitwise. |
| 7c | Shared initialization across sizes | **Verified / Decision** | Members are built first from one RNG stream, so for a given seed XS8 members 0–3 start identical to XS4 members 0–3; only routing masks differ. Paired size comparisons therefore share random numbers. This should be stated in any comparison, or decorrelated deliberately. |
| 8 | Cached member predictions | **Incorrect → fixed**, then **Verified** | The committed `evidence/verify_smoke.py` still targeted protocol v2 and crashed on any v3 run (`KeyError: 'final'`), so v3 had no independent check. Rewritten: it recomputes member scores from the checkpoint by hand and requires exact integer codes (and floats to 1e-6) against `pruning-members.npz` and `explore-members.npz`. It passes for XS4, XS8 and XS16 smoke runs. New tests cover agreement, a tampered selection with a forged lock, and a v2 layout. |
| 9a | Optimized versus original arithmetic | **Verified** | The batched `torch.bmm` forward matches a **verbatim copy** of the upstream `3eaeb444` forward to 1e-12 in float64 (outputs and every MLP gradient), with exact quantized codes. In float32 at initialization, 0 of 12.8 M first-layer codes differ. Effect on full training trajectories: not measured. |
| 9b | NEQ versus software LUT versus RTL | **Verified** (software) / **Unresolved** (RTL) | `check_luts.py` on the smoke checkpoint: 17,920 of 17,920 LUT codes match, 0 argmax disagreements, and 64 of 64 Verilog case entries for one neuron match. Per-member module emission is commented out (`src/logicnets/nn.py:385–411`), so no complete netlist exists. No simulator or Vivado is available. |
| 10 | NeuraLUT and LogicNets reproduction | **Unresolved** | No standalone NeuraLUT-XS (N = 1) run, no LogicNets JSC-S/M/L run, and the LogicNet-S ensemble exists only at `26260fb3` (not ported). Pilot numbers on the exposed test (*reported*): XS4 71.01 / 71.21 (100 epochs on 32,768 rows) versus 71.1 published; XS16 71.10 (20 epochs) versus 72.9; S32 71.96 (10 epochs) versus 74.4; MNIST 84.5 (5 epochs) versus 95.5. Only XS4 is close, and it used a different dataset, budget and training-set size. |
| 11 | Consistency with the paper | **Partly verified** | Structure matches §5 and Fig. 7: shared 6-bit quantizer, learned fan-in-1 routing, member quantizers, extra output layer, common scale, summation. Discrepancies are items 1b, 5 and 6. The paper reports single numbers with no variance, seeds, epochs, optimizer, split or selection rule, and the code link (`KastnerRG/amigolut`) is a placeholder (*reported*). |
| 12 | Library imported from another tree | **Incorrect → fixed** | The pinned venv's editable install points at the **worktree's** `src/`, so running without `PYTHONPATH=src` used a different tree than the commit recorded in `run.json`. `baseline.check_sources()` now aborts `baseline.py` and `study.py` in that case. |
| 13 | Clean-tree provenance | **Incorrect → fixed** | The untracked `output/` folder made every run record `dirty: true`. It is now git-ignored, and `git status --porcelain` is empty. |
| 14 | BatchNorm train/eval gap at smoke scale | **Observed** | In smoke epochs 1–9, training loss falls from 1.61 to 1.30 while validation stays at exactly ln 5 with all 1,024 rows tied. BN running statistics lag after 2 updates per epoch. This is expected at that scale but would invalidate early-epoch selection on a tiny budget. |

## 2. What the pilot does and does not show

The XS4 pilot reaching 71.0–71.2% against the published 71.1% is a sanity
check that the model trains, not a reproduction. It used a different data file
(1b), 32,768 of about 650,000 training rows, 100 instead of 1,000 archived
epochs, 2-bit instead of 3-bit archived member outputs, mean instead of sum
loss, and a test set it later reused. Two seeds cannot bound the
seed-to-seed spread. The XS16, S32 and MNIST gaps are consistent with
undertraining, but the cause is not established.

## 3. Changes made in this audit

| File | Change | Test |
|---|---|---|
| `examples/jet_substructure/baseline.py` | `logits` refuses non-hybrid models. New runs refuse to train on v3 held-out rows. `check_sources()` checks the library tree. | `test_aggregation_requires_hybrid_sum`, `test_cli_refuses_v3_held_out_rows`, `test_compact_training_prefix_stays_inside_v3_training_role`, `test_library_must_come_from_this_checkout` |
| `examples/jet_substructure/study.py` | Calls `check_sources()`. | as above |
| `evidence/verify_smoke.py` | Rewritten as an independent v3 verifier (v2 version kept at `ddf317f6`). | `test_verify.py` (3 tests) |
| `examples/jet_substructure/test_baseline.py` | Verbatim-original forward equivalence; manual accuracy fixture updated for the guard. | `test_original_forward_matches_batched_projection` |

The original training path (`train.py`, `training_methods.py`, `models.py`,
`ensemble.py` forward semantics) is unchanged. Test count: 32 passing (one
needs the pilot checkpoint and was run from the worktree). Two legacy
integration tests that parse all 830,000 rows (`test_real_input_and_splits`,
`test_validation_only_cli`) were deliberately **not** run.

## 4. Decisions for the mentor meeting

1. **Dataset.** Accept OpenML 42468 as a documented substitute, or obtain the 197,362-test-row original.
2. **Target recipe.** Pick one recipe from the table in REPRODUCIBILITY.md §5: paper text (2-bit members, mean loss), archived code (3-bit members, sum loss, 1,000 epochs), or both as separate arms.
3. **Budget and convergence.** Approve a convergence pilot before fixing 100 epochs.
4. **Final evaluation set.** The old test set is adaptively reused. The 65,984 reserved rows are unexposed to evaluation but were in one pilot model's training data and share the pool with no event IDs. Decide which set supports a published number, and whether to freeze it now.
5. **Seeds and pairing.** Three seeds, with shared member initialization across sizes, or decorrelated?
6. **Baselines.** Add NeuraLUT-XS N = 1 and port LogicNet-S before any ensemble claim.
