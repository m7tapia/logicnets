# Learning guide: one JSC AmigoLUT ensemble, end to end

This guide follows a single batch through **this repository's** code, from the
ARFF file to a frozen pruning decision. Each chapter names the exact functions
to read, explains the mechanism, and ends with exercises you can check yourself.
Line numbers refer to commit `88981314` plus the audit changes and may drift.

Setup for every exercise (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) §1):

```bash
export PYTHONPATH=src:examples/jet_substructure:examples
```

Several exercises use a finished smoke run. Create one once (about 10 s). It uses
the primary recipe (CERNBox, summed members, 3-bit member outputs), so it needs
`runs/jsc_cernbox.h5` (REPRODUCIBILITY §2). With only the OpenML file, add
`--dataset openml` to `prepare`.

```bash
R=runs/learn && python examples/jet_substructure/study.py prepare --root $R && for s in train select explore; do python examples/jet_substructure/study.py $s --root $R --members 4 --seed 1101 --smoke; done
```

`X` below means `$R/smoke-xs4-1101`.

---

## 1. How the dataset flows through the system

**Read:** `baseline.read_jets` (`examples/jet_substructure/baseline.py:40`),
`study.indices` (`study.py:66`), `study.active_rows` (`study.py:160`),
`study.partitions` (`study.py:167`), the batch loop in `baseline.fit`
(`baseline.py:208`).

1. **Raw file to arrays.** `read_jets` checks the file's MD5, reads the ARFF
   header, and checks that the attribute names equal the 16 features in
   `config/yaml_IP_OP_config.yml` plus `class`. Features become float32, and labels
   g/q/w/z/t become integers 0–4. With `rows=`, pandas' `skiprows` callback skips
   every other line, so held-out rows are never parsed. The CERNBox file has its
   own reader, `read_cernbox` (`baseline.py:81`), which checks the SHA-256 and
   returns only the requested HDF5 rows, in the order requested.
2. **Row IDs, not data, define the roles.** For OpenML, `indices()` reproduces two old
   `train_test_split` calls on `np.arange(830000)`, giving 20% pilot test (seed 42)
   and 8,192 pilot validation (seed 43). It then cuts the remaining permutation
   into train, checkpoint, pruning and explore. These are integers, so they can
   be hashed and committed (`evidence/jsc-v3.json`) without touching the data.
   `indices('cernbox')` (via `cernbox_roles`, `study.py:56`) keeps the authors'
   seed-42 20% test split as the final test and cuts the remaining pool, permuted
   with seed 43, into checkpoint, pruning, explore, reserve and train
   (`evidence/jsc-cernbox-v1.json`).
3. **Scaling.** `partitions(active, role)` parses `train ∪ role`, fits
   `StandardScaler` on the training rows only, and applies it to both. If the
   scaler saw checkpoint rows, information about them would leak into the inputs.
4. **Batches.** `fit` draws `torch.randperm(len(x), generator=g)` each epoch and
   splits it into chunks of 1,024. Every member sees the same batch, the "dependent
   averaging" of paper §2.1. Bagging would give each member its own resample. The
   SHA-256 of each permutation is logged so batch order can be compared across
   ensemble sizes.

Shapes: `x` is `[rows, 16]` float32, z-scored. `y` is `[rows]` int64.

**Exercises**

1.1 Without running code, write down the development positions of the smoke
`pruning` role. Then check with
`python -c "import study; s=study.indices(); print(study.active_rows(s, True)['pruning'][:3], s['train'][3072:3075])"`.

1.2 Use `test_split_and_scaling` in `test_baseline.py` as a model. Write a five-line
check that adding 1,000 to every *checkpoint* feature leaves the *training*
tensor returned by `partitions` bit-identical. Why does this prove the scaler is
train-only?

1.3 The protocol hashes row IDs as little-endian int64 (`study.manifest`). What
could go wrong if it hashed `ids.tobytes()` with the platform's default dtype?

---

## 2. How a single NeuraLUT model works

**Read:** `JetSubstructureNeqModel.__init__` (`models.py:32`), `SparseLinearNeq`
(`src/logicnets/nn.py:483`) and its `forward` (`nn.py:644`), `FeatureMask`
(`nn.py:1049`).

A member is two **NEQ layers** (neuron equivalents), 16 → 64 → 5. Each NEQ neuron:

1. **Picks `fan_in` = 3 inputs.** `FeatureMask` draws a fixed random subset per
   neuron (`imask`, not trainable). `x[:, self.imask]` gathers them, giving shape
   `[B, out, 3]`.
2. **Runs its own small residual MLP** (NeuraLUT's idea). With `width_n` = 16:
   `h = relu(fc1(x))`, `h = relu(fc2(h) + res0(x))`, `r = res1(h)`,
   `h = relu(fc3(h))`, `y = fc4(h) + r`. Each `SparseLinear` stores one weight
   row per (neuron, hidden unit), so neurons share nothing. The audit's batched
   `project` helper (`nn.py:655`) computes the same products with `torch.bmm` and
   is tested against the original code in
   `test_original_forward_matches_batched_projection`.
3. **Quantizes its output** through BN and a 2-bit quantizer (chapter 3).

**Why "LUT"?** Each neuron sees 3 inputs × 2 bits = 6 input bits, so its whole
function, however deep the MLP inside, is a 64-row truth table: exactly one
Xilinx LUT6 per output bit. `calculate_truth_tables` (`nn.py:699`) enumerates
all 64 inputs after training. The MLP width costs training compute, not FPGA LUTs.
Fan-in and bit width set the hardware cost.

**Exercises**

2.1 By hand, count the trainable MLP parameters (`fc*`, `res*`, weights and
biases) of member layer 1 (16 → 64, fan-in 3, width 16) and layer 2 (64 → 5).
Check with
`sum(p.numel() for n,p in layer.named_parameters() if n.startswith(('fc','res')))`
on `baseline.build(study.configuration(4,1101)).ensemble[1].module_list[0]`.

2.2 How many truth-table rows does one layer-2 neuron need? Does it depend on
`width_n`? Confirm with `len(layer.neuron_truth_tables[0][1])` after
`generate_truth_tables(model)` on a small model.

2.3 `test_original_forward_matches_batched_projection` compares in float64 with
tolerance 1e-12. Why would the same test at float32 need a tolerance, and why
might even a 1e-7 difference matter after a quantizer?

---

## 3. How quantization is implemented

**Read:** `QuantBrevitasActivation` (`src/logicnets/quant.py:57`, `forward` at
`:168`, `get_scale_factor_bits` at `:110`, `get_state_space` at `:122`). Then
inside the pinned Brevitas, `IntQuant.to_int` (`brevitas/core/quant.py` around
line 655) and `round_ste` (`brevitas/function/ops_ste.py:45`).

A LogicNets quantizer is a pipeline:
`pre_transforms` (BatchNorm, sometimes a learned bias) → Brevitas activation →
`post_transforms`. The Brevitas part divides by a **learned scale** `s`
(`ScalingImplType.PARAMETER`), clamps to the integer range, rounds, and multiplies
by `s` again. The output is a float that can only take values `k·s`:

- 2-bit signed `QuantHardTanh` (member input and output, common output): k ∈ {−2, −1, 0, 1}. The range is asymmetric.
- 2-bit unsigned `QuantReLU` (hidden): k ∈ {0, 1, 2, 3}.
- 6-bit signed shared input: k ∈ {−32, …, 31}.

Rounding has zero gradient almost everywhere, so Brevitas uses a
**straight-through estimator**: the forward pass rounds, and the backward pass
treats rounding as the identity. That is how loss gradients reach weights
below a quantizer, and also reach `s` itself.

`bin_output()` switches the same module to return the integers `k` (`quant.py:168–172`).
Truth-table generation uses this, and so does the integer-code accuracy in the study.

**AmigoLUT's hybrid boundary (paper Fig. 7, right).** A shared 6-bit input quantizer
feeds a learned fan-in-1 routing layer, so each member re-quantizes each feature to
its own 2-bit scale, costing one LUT6 per output bit. At the end, a diagonal map, BN
and **one common** 2-bit quantizer put every member on the same scale `s`, so the
hardware can add integer codes. Without the common scale, summing would need a
multiplier per member.

**The bit-width trap.** `shared_output_bitwidth` in the YAML sets the *member's*
last quantizer (`models.py:67`). The *common* quantizer reads `output_bitwidth`
(`ensemble.py:95`). The archive uses 3, the paper's Table 3 implies 2, and the study uses 2.

**Exercises**

3.1 Load `X/best.pt` into `baseline.build(...)`, as in `check_luts.py`'s `__main__`.
Print `model.output_quant_layer.output_quant.get_scale_factor_bits()` and
`get_state_space()`. At initialization the scale is 1.33/2 = 0.665. How far has training moved it?

3.2 Predict, then measure, the gradient of `b(x).sum()` with respect to `x` for
`x = torch.linspace(-3, 3, 13, requires_grad=True)`, where
`b = model.output_quant_layer.output_quant.brevitas_module` (the bare quantizer,
without its BatchNorm pre-transform). Where is it 1 and where 0, and why are the two
clip points not symmetric? Then repeat through the full `QuantBrevitasActivation`
in eval mode and explain why the nonzero value is no longer 1.

3.3 With 4 members each emitting a 2-bit signed code, what is the range of the
summed code, and how many bits does the adder need? Compare with `calculate_bits`
(`nn.py:289`), which assumes unsigned codes. Is it correct for signed ones?

---

## 4. How ensemble training works

**Read:** `AveragingJetNeqModel.__init__` (`ensemble.py:34`), `hybrid_outputs`
(`ensemble.py:126`), `pytorch_forward` (`ensemble.py:134`), `baseline.build`
(`baseline.py:165`), `baseline.logits` (`baseline.py:175`).

`self.ensemble` is a `ModuleList` of
`[input routing layer, member 0, …, member N−1, output layer]`. `hybrid_outputs`:

1. `ensemble[0](x)` quantizes to 6 bits, routes, and returns `[B, 16·N]`.
2. `.split(16)` gives each member its own 16 routed features. Each member returns `[B, 5]`.
3. Concatenation gives `[B, 5·N]`. The diagonal output layer, BN and the common
   quantizer return `[B, 5·N]`, reshaped to `[B, N, 5]`.

`pytorch_forward` **sums** over members. `baseline.logits` divides by N when
`aggregation == 'mean'`, as the paper's text describes. The primary recipe keeps
the sum, as the archived code does (`study.PRIMARY_RECIPE`); mean is an ablation.
There is **one** model, **one** loss and **one** optimizer. Members are not trained
separately; each member's gradient depends on the others through the softmax of
the combined output.

`build` seeds Python, NumPy and Torch, then constructs members **in order**. For a
given seed, the first four members of XS8 or XS16 start identical to XS4's members;
only the routing masks drawn afterwards differ (AUDIT 7c).

**Exercises**

4.1 Verify the shared-initialization claim with `torch.equal` on
`build(configuration(4,1101)).ensemble[1]` against `build(configuration(8,1101)).ensemble[1]`.
Then decide: does this help or hurt a paired XS4 versus XS8-pruned-to-4 comparison?

4.2 On the smoke checkpoint, show that mean and sum logits give identical
`argmax` on 256 synthetic rows but different cross-entropy. Explain the
difference as a softmax temperature.

4.3 Draw the data path of `hybrid_outputs` for N = 2 with every tensor shape
labelled. Then explain why `members._check` (`members.py:13`) refuses models whose
output mask is not the identity.

---

## 5. How loss and backpropagation work

**Read:** the inner loop of `baseline.fit` (`baseline.py:208`).

Per batch:

```
optimizer.zero_grad(set_to_none=True)     # forget last batch's gradients
loss = cross_entropy(logits(model, x[i]), y[i])
loss.backward()                           # autograd fills p.grad for every parameter
optimizer.step()                          # AdamW update
scheduler.step()                          # cosine LR, per batch
```

- **Cross-entropy** takes raw logits `z` and integer labels:
  `−log softmax(z)[y]`, averaged over the batch. Its gradient with respect to `z`
  is `softmax(z) − onehot(y)`. With mean aggregation, each member's summed score
  receives that gradient times 1/N.
- **Backpropagation** applies the chain rule back through the common quantizer
  (STE), BN, the diagonal map, each member's NEQ layers, the routing layer and
  the 6-bit input quantizer. BN in training mode normalizes with **batch**
  statistics and updates running averages for later evaluation.
- **AdamW** keeps running averages of each gradient and its square
  (betas 0.5 and 0.999) and takes steps of about `lr · m / sqrt(v)`. Weight
  decay is 0 for JSC, so the parameter-group exclusions in `fit` are inactive.
- **Schedule.** `CosineAnnealingWarmRestarts(T_0 = steps_per_epoch · 100)`
  stepped per batch decays the learning rate over 100 epochs. The archived 1,000
  epochs would restart it 10 times.

**Exercises**

5.1 For logits `[0.6, −0.6, 0, 0, 0.6]` and label 4, compute the cross-entropy by
hand, then with `torch.nn.functional.cross_entropy`.

5.2 Confirm `softmax(z) − onehot(y)` with autograd for one row. Then show that
dividing `z` by 4 divides that gradient by 4. What does that do to the effective
learning rate of the member weights under AdamW, which normalizes gradient scale?

5.3 Print the learning rate at every update of the smoke run (2 updates per
epoch, 20 epochs, `T_0` = 200). How much of the cosine cycle does smoke cover? Why
does that make smoke accuracy uninformative?

---

## 6. How validation and checkpoint selection work

**Read:** `baseline.evaluate` (`baseline.py:187`), the selection lines at the end of
`fit`, `baseline.restore` (`baseline.py:267`), `study.train_run` (`study.py:205`),
`members.tie_split_accuracy` (`members.py:85`).

After every epoch, `evaluate` switches to `model.eval()` (BN uses running
statistics) under `torch.no_grad()` and scores the **checkpoint role**. It
records FP32 argmax accuracy, cross-entropy, and **tie-split accuracy**. Because
outputs are small integer codes, classes often tie for first place. Tie-split
gives credit 1/t when the true class is among t tied maxima, which is unbiased
under random tie-breaking. Argmax would always favour the lower class index.

`fit` saves `best.pt` only when the criterion is *strictly* greater, so the
**first** maximum wins. `restore` reloads with `strict=True`, re-scores the
checkpoint rows and requires identical metrics and config: a replay test.
`train_run` re-derives the best epoch from `epochs.jsonl` as a second check.

Why a separate role? Choosing the epoch is fitting a hyperparameter. Choosing it
on the test set (`training_methods.py:155`, original code) makes the test score
optimistically biased.

**Exercises**

6.1 From `X/epochs.jsonl` alone, find the selected epoch with a one-liner, and
explain why epochs 1–9 all report exactly 20.0% and loss 1.6094 (= ln 5).

6.2 Test the BN explanation: score the epoch-18 checkpoint on the checkpoint rows
in `train()` mode (batch statistics) versus `eval()` mode. Use
`study.partitions(study.active_rows(study.load_indices(R), True), 'checkpoint')`
for the data.

6.3 Build a 3-row, 5-class integer score matrix where argmax accuracy is 2/3 but
tie-split accuracy is 1/2. Check with `members.tie_split_accuracy`.

---

## 7. How inference and evaluation work

**Read:** `members.member_outputs`, `subset_logits`, `slice_model`
(`members.py:36–83`), `study.cached_members` (`study.py:262`), `study.measure`
(`:150`), `members.selections` (`members.py:98`), `study.compare_primary` (`:250`),
`study.analyze` (`:280`), `check_luts.py`, `evidence/verify_smoke.py`.

1. **Member scores once.** `cached_members` runs the frozen checkpoint over a role,
   stores `[rows, N, 5]` scores after the common quantizer, and asserts on every
   batch that cached subset sums equal both the full model and a physically sliced
   smaller model. Later stages reuse the cache.
2. **Subset inference** is a sum over chosen members, divided by k. The diagonal
   output map keeps members independent, so a subset's output is exactly what a
   smaller physical ensemble would produce.
3. **Select (pruning role only).** Rank members by standalone tie-split accuracy,
   greedily remove the member whose loss hurts least, draw 32 random orders, and
   enumerate every subset of the primary size. Freeze the minimum-loss subset in
   `selection.json` and lock its hash.
4. **Explore (disjoint role).** Recompute the same subsets' metrics, reuse the
   frozen reference, and never re-rank. Picking a winner here and reporting its
   score here would reintroduce selection bias.
5. **LUT inference.** `generate_truth_tables` plus `lut_inference` replace every
   neuron's MLP by table lookup on integer codes. `check_luts.py` shows that
   tables and the float model agree code for code.
6. **Independent audit.** `evidence/verify_smoke.py` recomputes all of the above
   without importing the study code.

There is deliberately no final-test stage. Opening the reserved rows is a single,
pre-registered event after every choice is frozen.

**Exercises**

7.1 With NumPy only, load `X/pruning-members.npz`, compute the integer codes
`round(scores/scale)`, and recompute `correct` and `tie_split_accuracy_pct` for
subset `0,2`. Compare with `X/selection.json`.

7.2 Run `python examples/jet_substructure/check_luts.py X/best.pt`. Explain
why `argmax_disagreements` can be nonzero while `integer_top_ties` is also nonzero,
and why the script only fails on a disagreement *off* a tie.

7.3 Change one number in `X/selection.json`, rewrite `selection.sha256` to match,
and run `python evidence/verify_smoke.py $R`. Which check catches it, and why is
the hash lock alone insufficient?

---

## Where to go next

Read [AUDIT.md](AUDIT.md) §4 and prepare a one-paragraph position on each
decision before meeting your mentor.
