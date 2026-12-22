# AmigoLUT baseline audit · 2026-12-21

Scope: the JSC NeuraLUT-XS hybrid ensemble on branch `vincent/baseline-reproduction`
(audited at `88981314`, then changed as described in §3; second pass on the same
day at `f842964f`, §3b). The branch descends from the original NeuraLUT ensemble
commit `3eaeb444`: `git merge-base --is-ancestor 3eaeb444 HEAD` succeeds, with 17
commits on top, and the original training path is unchanged. This audit re-checks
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
| 1b | Same data as the paper | **Resolved: strongly supported** | All 13 archived JSC accuracies are exact multiples of 1/197,362, and OpenML gives 166,000 test rows. The CERNBox file (`cernbox.cern.ch/s/jvFd5MoWhGs1l5v/download`, SHA-256 `a589f4dc…ad78d`, 986,806 rows, no duplicates) run through the **unmodified** `dataset.py` gives exactly 789,444 / **197,362**. The test rows are the seed-42 split positions, identical bit for bit. S32's 74.4196% is exactly 146,876 / 197,362. Not proof: there is no published checksum, and a row count cannot rule out another file with the same size. The `index.php/s/…` URL returns 401; the `/s/…/download` URL works. |
| 1c | Duplicate rows across roles | **Verified** (development rows) | `read_jets(rows=all 589,824 v3 development IDs)` raises on any repeated float32 vector, and none were found. The earlier report of no duplicates across all 830,000 rows was *not* re-run, because that would read test rows. OpenML has no event IDs, so correlated jets from one collision cannot be grouped. |
| 1d | OpenML versus CERNBox | **Verified: different samples** | 0 of 830,000 OpenML float32 feature vectors occur in CERNBox. The median nearest-neighbour distance from OpenML to CERNBox (0.281 SD units) equals CERNBox's own (0.286), so these are independent jets, not reprocessed copies. Feature means shift by up to 0.23 SD (`j_zlogz`). Class shares agree within 0.1 pp. OpenML results are not comparable with Table 4. |
| 2a | Split separation in `study.py` (v3) | **Verified** | `evidence/verify_smoke.py` rebuilds all four roles from the raw permutations (seed 42 for test, seed 43 for validation), checks them against the committed hashes in `evidence/jsc-v3.json` and checks them disjoint from the pilot test, the pilot validation and 65,984 reserved rows. The scaler is fit on training rows only. |
| 2b | Separation in the original code | **Incorrect** (preserved) | `train.py:55` uses the training split as "validation". `training_methods.py:155` saves `best_accuracy.pth` at the best **test** accuracy. Kept unchanged as the faithful original; `baseline.py` and `study.py` bypass it. |
| 3 | Previously exposed test data | **Verified exposure** | The pilot scored the old 166,000-row test set for six runs, plus one earlier dirty run (*reported*, `runs.csv`), after choosing checkpoints on the old 8,192 validation rows. Run `xs4-full` trained on **all** old training rows, including every v3 role and the reserved tail. v3 excludes old test and validation; the reserved rows have never been *evaluated*. **Fixed:** new `baseline.py` runs now refuse `--limit 0` or more than 524,288 rows (`--allow-v3-rows` to override). |
| 4a | Checkpoint selection, v3 | **Verified** | The first epoch with maximum checkpoint-role tie-split accuracy is selected. The independent verifier re-derives the epoch from `epochs.jsonl`, matches `best.pt`, and recomputes the checkpoint metrics from the weights. |
| 4b | Selection criterion and budget | **Decision, experiment prepared** | The paper states no training hyperparameters. The archived budget is 1,000 epochs (10 cosine cycles), the study's 100 (one cycle). An XS4 1,000-epoch run with `best-eNNNN.pt` snapshots every 100 epochs answers both questions in one run (REPRODUCIBILITY §5, Step 1). That a snapshot equals a shorter run is tested (`test_budget_snapshots_match_shorter_runs`). |
| 5 | Summed versus averaged logits | **Decided: sum** (mean kept as ablation) | Archived code trains on the **sum** (`ensemble.py:134`); paper §2.1 says *averaged*. Git history: `6eb97d51` (2024-10-02) introduced the sum and the member bit-width override, and `5a27e894` (2024-11-27) added the archived XS4 config that uses them. Primary recipe: sum. `--aggregation mean` stays for the ablation. A test checks that training logits, `model(x)` and subset scores agree exactly under both rules (`test_member_precision_and_aggregation`, plus the exact checks in `cached_members`). **Fixed (latent):** `baseline.logits` refuses non-hybrid models, which would be divided by N twice. |
| 6 | Output bit widths | **Decided: 3-bit members, 2-bit common** (2-bit members kept as ablation) | Table 3 lists `2, 2`. The archived YAML's `shared_output_bitwidth: 3` overrides the **member's** last layer (`models.py:67`); the common quantizer reads `output_bitwidth: 2` (`ensemble.py:95`). S32 (3-bit members, sum) archived 74.4196% against the paper's 74.4%. This strongly supports the archived settings for at least that result, but not every Table 4 entry. A test checks that member codes are 3-bit and common codes 2-bit. |
| 7a | Seeds and determinism | **Verified** | Two independent smoke pipelines (train, select, explore) produced byte-identical `best.pt` and member caches, and identical epoch metrics and reports apart from time and command. |
| 7b | Thread dependence | **Verified constraint** | Retraining the same smoke run with 1 or 2 intra-op threads instead of 4 changes the checkpoint bytes. Bitwise replay therefore needs the same thread count (fixed at 4 in the scripts), machine and library build. Cross-machine replication is statistical, not bitwise. |
| 7c | Shared initialization across sizes | **Verified / Decision** | Members are built first from one RNG stream, so for a given seed XS8 members 0–3 start identical to XS4 members 0–3; only routing masks differ. Paired size comparisons therefore share random numbers. This should be stated in any comparison, or decorrelated deliberately. |
| 8 | Cached member predictions | **Incorrect → fixed**, then **Verified** | The committed `evidence/verify_smoke.py` still targeted protocol v2 and crashed on any v3 run (`KeyError: 'final'`), so v3 had no independent check. Rewritten: it recomputes member scores from the checkpoint by hand and requires exact integer codes (and floats to 1e-6) against `pruning-members.npz` and `explore-members.npz`. It passes for XS4, XS8 and XS16 smoke runs. New tests cover agreement, a tampered selection with a forged lock, and a v2 layout. |
| 9a | Optimized versus original arithmetic | **Verified** | The batched `torch.bmm` forward matches a **verbatim copy** of the upstream `3eaeb444` forward to 1e-12 in float64 (outputs and every MLP gradient), with exact quantized codes. In float32 at initialization, 0 of 12.8 M first-layer codes differ. Effect on full training trajectories: not measured. |
| 9b | NEQ versus software LUT versus RTL | **Verified** (software) / **Unresolved** (RTL) | `check_luts.py` on the smoke checkpoint: 17,920 of 17,920 LUT codes match, 0 argmax disagreements, and 64 of 64 Verilog case entries for one neuron match. Per-member module emission is commented out (`src/logicnets/nn.py:385–411`), so no complete netlist exists. No simulator or Vivado is available. |
| 10 | NeuraLUT and LogicNets reproduction | **Unresolved** (N = 1 now supported) | `study.py --members 1` trains a hybrid single member: the shared 6-bit input, routing and common output around one NeuraLUT-XS. That is the paired control for ensembling. It is not the plain `single_model` YAML. No standalone NeuraLUT-XS (N = 1) result exists yet, no LogicNets JSC-S/M/L run, and the LogicNet-S ensemble exists only at `26260fb3` (not ported). Pilot numbers on the exposed test (*reported*): XS4 71.01 / 71.21 (100 epochs on 32,768 rows) versus 71.1 published; XS16 71.10 (20 epochs) versus 72.9; S32 71.96 (10 epochs) versus 74.4; MNIST 84.5 (5 epochs) versus 95.5. Only XS4 is close, and it used a different dataset, budget and training-set size. |
| 11 | Consistency with the paper | **Partly verified** | Structure matches §5 and Fig. 7: shared 6-bit quantizer, learned fan-in-1 routing, member quantizers, extra output layer, common scale, summation. Discrepancies are items 1b, 5 and 6. The paper reports single numbers with no variance, seeds, epochs, optimizer, split or selection rule, and the code link (`KastnerRG/amigolut`) is a placeholder (*reported*). |
| 12 | Library imported from another tree | **Incorrect → fixed** | The pinned venv's editable install points at the **worktree's** `src/`, so running without `PYTHONPATH=src` used a different tree than the commit recorded in `run.json`. `baseline.check_sources()` now aborts `baseline.py` and `study.py` in that case. |
| 13 | Clean-tree provenance | **Incorrect → fixed** | The untracked `output/` folder made every run record `dirty: true`. It is now git-ignored, and `git status --porcelain` is empty. |
| 14 | BatchNorm train/eval gap at smoke scale | **Observed** | In smoke epochs 1–9, training loss falls from 1.61 to 1.30 while validation stays at exactly ln 5 with all 1,024 rows tied. BN running statistics lag after 2 updates per epoch. This is expected at that scale but would invalidate early-epoch selection on a tiny budget. |
| 15 | Final evaluation set | **Decision** | The CERNBox final test is the authors' 197,362-row split, which **they** used to select checkpoints. Our models never see it, but the architecture and recipe we copy were chosen against it. A 65,536-row reserve from the pool is also never read and is free of anyone's selection, though the authors trained on it. Neither is a new sample. OpenML is an independent but shifted sample (1d). No final-evaluation program exists yet, by design. |
| 16 | Legacy tests read all OpenML rows | **Incorrect → fixed** | Linking `runs/jets.arff` into this checkout enabled `test_real_input_and_splits` and `test_validation_only_cli`. In this session they parsed all 830,000 rows, including the 166,000 pilot-test rows, into memory. No model was scored on them. Both now need `LOGICNETS_READ_ALL_ROWS=1`. The CERNBox integrity checks (1b, 1c, 1d) also read every row, test rows included, by necessity. No model was evaluated there either. |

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

### 3b. Second pass (CERNBox, recipe, N = 1)

| File | Change | Test |
|---|---|---|
| `baseline.py` | `read_cernbox` (SHA-256 check, requested rows only, in order); per-epoch learning rates; optional `best-eNNNN.pt` snapshots | `test_cernbox_reader`, `test_cernbox_reader_rejects_other_files`, `test_budget_snapshots_match_shorter_runs` |
| `study.py` | `jsc-cernbox-v1` roles; final test and reserve refused; one recipe per root (`recipe.json`); `--dataset/--aggregation/--member-bits/--epochs/--snapshot-every/--sizes/--seeds` at prepare only; size 1; all sizes built from one YAML; `--root` required | `test_cernbox_roles_exclude_final_test_and_reserve`, `test_primary_recipe`, `test_member_precision_and_aggregation`, `test_sizes_share_member_initialization`, `test_matched_cost_and_config`, `test_synthetic_pipeline_and_cache` (both recipes; a cache refuses the other recipe) |
| `evidence/verify_smoke.py` | both protocols, both aggregations, size 1, learning rates, snapshots | `CernboxVerifierTests` (agreement, recipe drift) |
| `evidence/jsc-cernbox-v1.json` | role and held-out hashes | as above |
| `convergence.py` | per-cycle summary of `epochs.jsonl` | smoke run |

Smoke runs passed the independent verifier for XS1/4/8/16 (CERNBox, sum, 3-bit)
and XS1/4/8/16 (OpenML, mean, 2-bit). The latter reproduce the first pass's
smoke metrics exactly. A clean-tree rerun, with two runs trained concurrently,
gave bitwise-identical weights and member scores. Suite: 43 tests, OK, 3 skipped.

## 4. Decisions

Made (by the team, 2026-12-21): CERNBox is primary and OpenML is smoke and
fallback; the primary recipe is sum, 3-bit members, 2-bit common output and
NeuraLUT-XS; mean and 2-bit stay as ablations; the matrix is sizes 1/4/8/16 ×
seeds 1101–1103 with paired initialization.

Open:

1. **Budget rule.** Confirm the proposed rule (REPRODUCIBILITY §5, Step 1) **before** reading the convergence run.
2. **Final evaluation set.** The authors' test split (comparable with Table 4; exposed to their selection), the 65,536-row reserve (unselected; in their training data), or both, reported separately. Write the once-only evaluation step only after this decision.
3. **Training-set size.** The study trains on 625,604 rows, the authors on 789,444. Accept, or shrink the held-out roles.
4. **Pairing.** Shared member initialization across sizes is kept. State it in every size comparison.
5. **LogicNet-S ensemble** (`26260fb3`) remains unported.
