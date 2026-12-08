# idealpinn — what does an inverse PINN actually estimate?

A physics-informed neural network that infers a PDE coefficient from noisy data
minimises *data misfit + weight × PDE residual*. This repository answers, for
the heat equation, a question that is usually left to trial and error:

> If the network were perfectly expressive and perfectly trained, which number
> would it return, how far is that number from the best possible estimate, and
> what does the loss weight have to do with it?

The answer is computed in closed form (no network involved) and then checked
against real PINNs trained on the same data sets.

**Status: research code with first results, not a finished paper.** All seven
experiments have been run at the `paper` preset on one RTX 3050 in float32
(the forward benchmark in 1D and 2D only). The theory and the forward benchmark
stand. The network check stands too, after a rerun that replaced a fixed
collocation set with new points at every iteration: in the ensemble the network
estimate follows the closed-form estimate data set by data set (correlation
1.00, rms 0.05 / 0.07 / 0.26 CRB at ρ = 0.1 / 0.5 / 1). At ρ = 1 the network
moves away from the maximum-likelihood estimate by 0.89 CRB where the closed
form says 1.14, the difference being a constant offset of +0.25 CRB. Three
further runs at ρ = 1 show that the offset shrinks when the network is trained
longer and when it is made wider: each removes about a third of it, and both
together bring it from +0.24 to +0.09 ± 0.03 CRB, so that 92 % of the
predicted shift is reproduced. The networks move towards the closed-form value
as the approximation improves; a small offset is still there. Read
[Limitations](#limitations-and-open-questions) before quoting anything.

## The idea in five lines

* The L² residual penalty is the action of the *stochastic* heat equation
  u_t = α∇²u + ξ. The loss-weight ratio fixes the noise strength 1/β of ξ.
* Minimising the PINN loss over the field can be done exactly. What remains is
  a function of α alone: `tree(α) = rᵀ(σ²I + C_α/β)⁻¹r`. Its minimiser is the
  **ideal PINN estimate**.
* The exact marginal likelihood of the same model has one more term,
  `log det(I + C_α/(βσ²))`. The PINN objective leaves it out. That omission is
  the source of the bias.
* One dimensionless number controls everything: ρ = (model error allowed by
  the loss) / (measurement noise).
* All of this is compared with the Cramér–Rao bound, over thousands of
  pseudo-experiments, in three worlds: exact physics, random model error,
  unmodelled cooling.

Definitions and derivations: [`docs/THEORY.md`](docs/THEORY.md).

## Results so far

Units: CRB = Cramér–Rao bound of the exact-physics model. Design unless
stated: 1D, 5 sensors × 20 times (N = 100), σ = 0.02, α0 = 0.1.

### 1. Closed-form theory (paper presets, 4000 pseudo-experiments each)

Exact physics, `results/bias_vs_weight/paper/`:

| ρ | ideal PINN bias | ideal PINN sd | coverage of nominal 68 % interval |
|---:|---:|---:|---:|
| 0.03 – 0.1 | −0.00 … −0.01 | 1.01 – 1.02 | 0.68 – 0.73 |
| 0.32 | −0.11 | 1.27 | 0.84 |
| 1.0 | −1.14 | 2.06 | 0.84 |
| 2.2 | −3.97 (3 % of estimates at the scan edge) | 2.47 | 0.78 |

* Equal loss weights correspond to ρ ≈ 0.08 for this design: there the ideal
  PINN is the maximum-likelihood estimate to within the Monte-Carlo error.
* Up-weighting the data moves ρ up. By ρ = 1 the estimate is biased by about
  one CRB and its spread has doubled.
* At fixed ρ = 1 the bias is larger for more data: −0.31 (N = 30), −1.14
  (N = 100), −4.78 (N = 360, 5 % of estimates at the edge of the scan range).
  These three designs also differ in sensor count, so this is not a clean
  scaling law.
* One loop at the same fixed ρ is biased the other way (+0.89 at ρ = 1). With
  ρ learned from the data it is close to the bound again (bias −0.01, sd 1.12).

Imperfect physics, `results/misspecification/paper/table.md` (RMSE/CRB, and
coverage in brackets):

| world | MLE | ideal PINN, ρ = 1 | one loop, ρ = 1 | one loop, learned ρ |
|---|---:|---:|---:|---:|
| exact | 0.98 (0.68) | 2.30 (0.85) | 2.22 (0.88) | 1.05 (0.72) |
| random model error, ρ_true = 1 | 5.72 (0.14) | 3.78 (0.60) | 3.40 (0.69) | 3.44 (0.67) |
| random model error, ρ_true = 3 | 17.8 (0.04) | 10.8 (0.19) | 9.50 (0.23) | 7.05 (0.69) |
| unmodelled cooling, h = 0.05 | 2.74 (0.07) | 2.03 (0.91) | 2.82 (0.77) | 2.63 (0.21) |

* When the model error is real, the hard-constrained fit is badly
  over-confident (14 % coverage instead of 68 %). The learned-ρ marginal
  likelihood stays calibrated and reaches the bound of that world (3.38 CRB
  at ρ_true = 1).
* Nothing here repairs a deterministic missing term. The ideal PINN's good
  score for cooling at ρ = 1 is a cancellation of two biases of opposite sign
  (its bias is +1.85 at ρ = 0.3 and −4.83 at ρ = 3).

Resolution dependence, `results/uv_divergence/paper/`: the point variance of
the implied model-error field converges in 1D (0.806), grows logarithmically
in 2D and linearly in 3D with the spectral cut-off Λ. In 2D at fixed loss
weights the ideal PINN bias moves from −0.64 (Λ = 4) to −2.12 (Λ = 64), with
the steps shrinking (−2.02 at Λ = 32). So with point data the meaning of a
loss weight depends on the resolution of the network when d ≥ 2.

### 2. Trained networks versus the closed form

The `paper` runs were repeated with the fix. They now follow the closed form at
every ρ: in the 64-data-set ensemble the network estimate tracks the
closed-form estimate *for each individual data set*, with correlation 1.00 and
an rms deviation of 0.05, 0.07 and 0.26 CRB at ρ = 0.1, 0.5 and 1. At ρ = 1 the
network reproduces 78 % of the predicted shift away from the MLE; what is
missing is the same +0.25 CRB for every data set. The first run, which used
one fixed collocation set, is
kept below because the way it failed is the evidence that the closed-form loss
value is a usable diagnostic.

#### First paper run (fixed collocation points): the failure

`results/pinn_vs_ideal/paper/`: 4 data sets × 4 values of ρ, each trained both
as a tanh MLP and as a Fourier-feature MLP (1298 parameters, 4096 collocation
points). Levenberg–Marquardt (LM) ran 800 iterations, Adam 60 000 steps, so 16
networks per column. RTX 3050, float32, 92 minutes in total. Entries are the
mean over the four data sets of (PINN − tree)/CRB: 0 means the trained network
landed on the ideal PINN estimate. The last column is the closed-form
prediction.

| ρ | MLP + LM | MLP + Adam | Fourier + LM | Fourier + Adam | theory (tree − MLE)/CRB |
|---:|---:|---:|---:|---:|---:|
| 0.1 | −0.03 | −3.30 | −0.00 | −0.38 | −0.00 |
| 0.3 | +0.02 | −0.95 | −0.13 | −0.14 | −0.07 |
| 1.0 | +0.31 | −0.62 | −3.29 | −0.06 | −1.32 |
| 2.0 | −25.92 | −0.44 | −7.13 | −0.26 | −4.19 |

The means hide what the individual networks did:

* **ρ = 0.1 and 0.3, MLP + LM: solid.** All eight networks are within
  0.08 CRB of the ideal estimate.
* **ρ = 1, MLP + LM: the +0.31 is an average of +1.14, +1.54, −1.70 and
  +0.24.** Only one of the four networks is on the ideal estimate.
* **ρ = 2, MLP + LM:** two networks ended at α = 0 (−52.7 and −52.3 CRB),
  the other two at +1.26 and +0.09.
* **Fourier + LM** is within 0.005 CRB at ρ = 0.1 and off by up to 14 CRB at
  ρ ≥ 0.3.

The cause is visible in the loss. The closed form gives the lowest value the
loss can have in the continuum, so a training loss *below* it means the
network satisfies the PDE at the training points and not between them.
`mse_res_dense` in `results.json` is the residual on 16 384 fresh points, and
with it the 32 LM networks split cleanly:

| LM networks, both architectures | n | loss/ideal on training points | loss/ideal on fresh points | \|PINN − tree\|/CRB |
|---|---:|---:|---:|---:|
| fresh-point loss within 11 % of ideal | 15 | 1.002 – 1.10 | 1.003 – 1.10 | median 0.01, largest 0.24 |
| all others | 17 | 0.42 – 3.02 (12 of them below 1) | 1.5 – 2300 | median 1.70, largest 52.7 |

* Every network whose loss is honest (same on fresh points as on training
  points, and close to the ideal value) is on the ideal estimate. Every
  network that left it has a fresh-point loss far above the ideal value.
* The networks did reach the ideal estimate first and left it later. At
  ρ = 1 the four MLP networks were within 0.16–0.37 CRB at iteration 300.
  Three of them moved away afterwards, while their training loss sank to
  0.97–1.04 of the ideal value and their fresh-point loss rose to 6.5–6.9
  times it. The figure in `results/pinn_vs_ideal/paper/` shows the departure.
* So Fourier features are not "harder to optimise" here. They make the
  over-fitting easier: 10 of the 12 Fourier networks at ρ ≥ 0.3 have a
  training loss below the ideal value.
* The two α = 0 networks at ρ = 2 are a different failure (loss 2.5–3.0
  times ideal, on fresh and training points alike): see section 3.
* Adam does not over-fit (fresh and training loss agree) and does not
  converge either: after 60 000 steps its loss is 1.02–1.9 times the ideal
  value and α is still moving. MLP + Adam is 0.4–3.3 CRB short. Fourier + Adam
  is within 0.5 CRB at every ρ, which may be agreement or may be a slow
  approach from below; the Adam columns should not be quoted as a test of the
  theory.

`results/pinn_ensemble/paper/`: 64 data sets × 3 values of ρ, MLP, 2048
collocation points, LM 600 iterations, 30 minutes. This run did not store the
fresh-point loss, so only the training loss is available. Split by that:

| ρ | training loss/ideal | n | median \|PINN − tree\|/CRB | rms |
|---:|---|---:|---:|---:|
| 0.1 | below 0.99 | 2 | 1.99 | 2.19 |
| 0.1 | 0.99 – 1.01 | 43 | 0.01 | 0.02 |
| 0.1 | 1.01 – 1.05 | 19 | 0.03 | 0.06 |
| 0.5 | below 0.99 | 17 | 2.16 | 2.48 |
| 0.5 | 0.99 – 1.01 | 9 | 2.23 | 2.32 |
| 0.5 | 1.01 – 1.05 | 32 | 0.10 | 0.69 |
| 0.5 | 1.05 – 1.2 | 6 | 0.11 | 0.11 |
| 1.0 | below 0.99 | 16 | 3.74 | 5.14 |
| 1.0 | 0.99 – 1.01 | 4 | 1.99 | 2.06 |
| 1.0 | 1.01 – 1.05 | 13 | 2.10 | 3.33 |
| 1.0 | above 1.05 | 31 | 0.44 | 1.83 |

* **ρ = 0.1: solid.** 62 of 64 networks are within 0.17 CRB of the ideal
  estimate for their data set (median 0.02, correlation 0.93 including the
  two outliers). The two outliers (1.1 and 2.9 CRB) are the two with a loss
  below the ideal. The mean over all 64 is +0.27 CRB, and the ideal estimate
  on the same 64 data sets has +0.25, so the network follows the closed form;
  the expectation of −0.03 has a sampling error of 0.13 with 64 data sets.
* **ρ = 0.5 and 1: not usable.** 17 and 16 networks are below the ideal loss.
  The rule used in this run ("certified" = training loss within 1 % of
  ideal) picks networks on their way down through the ideal value: the 9 and
  4 certified networks are 2 CRB off, while the networks at 1.01–1.2 times
  the ideal loss, which have not over-fitted yet, are the ones near the ideal
  estimate. The certified bias and spread at these ρ
  (+0.18 / 1.77 and −0.32 / 3.23 in `results.json`) mean nothing.
* Over all 64 networks: bias +0.27 / +0.02 / −1.53 CRB at ρ = 0.1 / 0.5 / 1
  (theory −0.03 / −0.28 / −1.14) and rms(PINN − tree) 0.39 / 1.62 / 3.28.
  The agreement of the last bias with the theory is not evidence, given the
  scatter.

#### The fix

1. **New collocation points at every LM iteration** (`resample_every=1`, in
   both presets of both experiments). The network cannot learn one point set,
   so the loss it minimises is the continuum loss up to sampling noise, and the
   training loss cannot fall below the ideal value by exploiting the points. It
   costs no extra time.
2. **Certification on the fresh-point loss**, which cannot be below the ideal
   value except by sampling noise. `pinn_ensemble` stores both losses and
   reports agreement in bands of the fresh-point loss.
3. **A longer α warm-up for `pinn_vs_ideal` at the `paper` preset** (150
   iterations instead of 40). Resampling alone does not cure the α = 0 collapse
   at ρ = 2; the warm-up does.

Before the paper reruns the fix was tried on 17 networks in short CPU runs, from
the same data and initial weights: none over-fitted, the four networks that had
failed went from −3.78, −8.90, −52.7 and −52.3 CRB to +0.16, −0.10, +0.22 and
+0.31, and the `quick` ensemble at ρ = 1 improved from 1.48 to 0.25 CRB rms.
Those runs are in `results/*/quick/`.

#### Paper rerun with the fix

`pinn_vs_ideal`, 4 997 s on the RTX 3050, 800 LM iterations, α warm-up 150.
Entries are (PINN − tree)/CRB, mean of four data sets and the worst of them:

| ρ | MLP + LM | worst | Fourier + LM | worst | theory (tree − MLE)/CRB |
|---:|---:|---:|---:|---:|---:|
| 0.1 | −0.01 | 0.01 | +0.00 | 0.00 | −0.00 |
| 0.3 | +0.01 | 0.02 | +0.01 | 0.02 | −0.07 |
| 1.0 | +0.24 | 0.32 | +0.13 | 0.18 | −1.32 |
| 2.0 | +0.38 | 0.53 | +0.09 | 0.16 | −4.19 |

* The four MLP networks at ρ = 1 were +1.14, +1.54, −1.70 and +0.24 before.
  They are +0.32, +0.20, +0.25 and +0.18 now, every one inside 0.32 CRB.
* MLP at ρ = 2 went from −25.9 (two α = 0 collapses) to +0.38, worst 0.53. The
  smallest α over the 16 MLP networks is 0.091, so nothing collapsed.
* Training and fresh-point loss now agree to about 1 % for the MLP (1.10
  against 1.10 at ρ = 1, 1.23 against 1.24 at ρ = 2) and to 3 % for the Fourier
  network at ρ = 2. No network is below the ideal loss. The over-fitting
  signature is gone.
* At ρ ≥ 1 the LM networks sit slightly *above* the tree value (15 of 16), with
  a fresh-point loss 7–27 % above the ideal value. Above means towards the MLE.
  For the MLP at ρ = 1 the offset is +0.22 CRB at iteration 300 and +0.24 at
  800, while the loss went from 1.15 to 1.10 times the ideal value; for the
  Fourier network it is +0.13 throughout, half as large. This run therefore
  pins the size of the offset but says little about its cause: 500 extra
  iterations inside one run did not move it, although the loss fell. Two
  separate runs in the ensemble at ρ = 1, one with three times the iterations
  and one with twice the width, are in the next subsection. Each removes about
  a third of the offset.
* It does not threaten the claim: the shift to be reproduced is 1.32 CRB at
  ρ = 1 and 4.19 CRB at ρ = 2, and the networks reproduce 1.08 and 3.81 (MLP)
  or 1.18 and 4.10 (Fourier) of it.
* The Adam columns are unchanged (MLP + Adam −3.30, −0.95, −0.62, −0.44;
  Fourier + Adam −0.38, −0.14, −0.06, −0.26): Adam never over-fit, and it never
  converged either.

`pinn_ensemble`, 1 749 s, 64 data sets × 3 values of ρ, LM 600 iterations.
"tree, same data" is the closed-form estimate on the same 64 data sets, so that
is the number the network should match; the theory column is the expectation
over data sets:

| ρ | bias PINN | bias tree, same data | theory bias | sd PINN | theory sd | rms(PINN − tree) | corr |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | +0.22 | +0.25 | −0.03 | 1.03 | 1.01 | 0.05 CRB | 1.00 |
| 0.5 | +0.06 | +0.00 | −0.28 | 1.42 | 1.56 | 0.07 CRB | 1.00 |
| 1.0 | −0.63 | −0.88 | −1.14 | 1.86 | 2.02 | 0.26 CRB | 1.00 |

* rms(PINN − tree) fell from 0.39 / 1.62 / 3.28 to 0.05 / 0.07 / 0.26.
* At ρ = 0.1 the 35 networks whose fresh-point loss is within 1 % of the ideal
  value sit at +0.17 CRB against a tree value of +0.18 on the same data, rms
  0.01 CRB. The expectation −0.03 has a sampling error of 0.13 with 64 data
  sets, so +0.25 is a property of this sample, and the network follows it.
* The bias columns of one sample of 64 data sets carry its sampling
  fluctuation (the MLE on these data sets is at +0.25 CRB, not 0). The clean
  comparison is the shift away from the MLE on the same data, where that
  fluctuation cancels (third panel of the figure):

  | ρ | closed form − MLE | PINN − MLE | theory expectation | PINN − closed form | slope |
  |---:|---:|---:|---:|---:|---:|
  | 0.1 | −0.00 ± 0.01 | −0.04 ± 0.02 | −0.01 | −0.030 ± 0.004 | 1.02 |
  | 0.5 | −0.25 ± 0.15 | −0.19 ± 0.15 | −0.26 | +0.059 ± 0.004 | 1.01 |
  | 1.0 | −1.14 ± 0.22 | −0.89 ± 0.22 | −1.12 | +0.247 ± 0.011 | 1.02 |

  "Slope" is from a straight-line fit of (PINN − MLE) against (closed form −
  MLE) over the 64 data sets. A slope of 1 with a constant offset means the
  network follows every data-set-to-data-set movement of the closed form and
  is displaced by the same small amount each time: +0.25 CRB at ρ = 1, where
  the closed form moves individual estimates by 2.05 CRB rms. All 64 networks
  at ρ = 0.5 and all 64 at ρ = 1 are on the same side. This is the offset
  discussed above. The fresh-point loss is 1.04 and 1.12 times the ideal value
  at ρ = 0.5 and 1.
* The correlation with the MLE is 0.99, 0.58 and 0.38 at ρ = 0.1, 0.5 and 1,
  against 1.00 with the closed form: the network is not returning the MLE.
* The 1 % certification threshold is now nearly empty at ρ ≥ 0.5 (0 of 64): no
  network reaches within 1 % of the ideal loss in 600 iterations. 60 of 64 are
  within 5 % at ρ = 0.5 and all 64 within 20 % at ρ = 1, and the rms column is
  the summary that does not depend on the threshold.
* The correlation of 1.00 is the strongest form of the claim: the network
  estimate follows the closed-form estimate data set by data set, not only in
  its average.

#### Where the +0.25 CRB offset comes from

Three runs at ρ = 1 on 16 data sets complete a 2 × 2 table: 1 800
Levenberg–Marquardt iterations instead of 600 (549 s), width 48 instead of 24
(4 898 parameters instead of 1 298; 1 335 s), and both together (3 919 s).
All use exactly the first 16 data sets of the paper run — the closed-form
estimates agree to the last digit, so the comparison is paired, network by
network. The first row is the paper run restricted to those 16 data sets (all
64 give +0.247 ± 0.011). Offset is (PINN − tree)/CRB; on these data sets
tree − MLE = −1.161:

| run | offset | rms(PINN − tree) | PINN − MLE | fresh loss / ideal |
|---|---:|---:|---:|---:|
| paper: width 24, 600 iterations | +0.241 ± 0.021 | 0.253 | −0.921 | 1.122 |
| width 24, 1 800 iterations | +0.156 ± 0.015 | 0.166 | −1.005 | 1.091 |
| width 48, 600 iterations | +0.150 ± 0.030 | 0.191 | −1.011 | 1.109 |
| width 48, 1 800 iterations | **+0.094 ± 0.033** | **0.160** | **−1.067** | **1.087** |

* Either change removes about a third of the offset: −0.085 ± 0.021
  (t = −4.1, 14 of 16 networks improved) for the extra iterations,
  −0.090 ± 0.023 (t = −3.9, 14 of 16) for the extra width. Both are paired
  differences on the same data sets.
* So the offset is neither only a matter of training time nor only of network
  size: improving either moves the networks towards the closed-form value, and
  the fraction of the predicted shift that is reproduced rises from 79 % to
  87 % with one change and to 92 % with both. The correlation with the
  closed form stays at 1.00.
* The two reductions roughly add. Both together remove −0.147 ± 0.028 CRB
  (t = −5.3). The sum of the two single effects is −0.175, so the combined
  effect is slightly smaller than the sum, by 0.028 ± 0.031, which is
  consistent with plain addition. Going from one change to both removes a
  further −0.06 ± 0.03 (t = −2.1 and −2.4).
* What is left at width 48 and 1 800 iterations is +0.094 ± 0.033 CRB, 2.8
  standard errors from zero, with the loss 8.7 % above the ideal value. So the
  offset has not been shown to vanish. Thirteen of the 16 networks are above
  the tree value and three are below (−0.03, −0.13, −0.22).
* The mean offset fell; the scatter between networks did not. The standard
  deviation of the offset over the 16 networks is 0.08 and 0.06 CRB at width
  24 (600 and 1 800 iterations) and 0.12 and 0.13 at width 48, so
  rms(PINN − tree) is no better for the largest run (0.160) than for width 24
  at 1 800 iterations (0.166). The wider networks are closer on average and
  less uniform. Sixteen data sets and one initial seed per configuration do
  not say why.
* No simple law links the offset to the loss: "offset ≈ 2 × (loss/ideal − 1)"
  fits the first row and the second within error but misses the third and
  fourth (0.22 against 0.15 ± 0.03, 0.17 against 0.09 ± 0.03), and inside one
  configuration the offset and the loss of a network are uncorrelated. Four
  configurations are not enough to extrapolate to where the offset ends.

### 3. Things that went wrong and are part of the story

* **α collapses towards zero** if it is trainable from the first iteration. A
  fresh network has u_t ≈ 0, so the residual is proportional to α and the
  optimiser shrinks α. In the first smoke ensemble 2 of 12 networks ended at
  α = 0.046 and α = 0.000. With α frozen for the first 40 iterations (now the
  default) none of the 8 networks in the rerun collapsed. The two runs differ
  in ensemble size and iteration count as well, so this is not a controlled
  comparison. At ρ = 2 forty iterations are not enough: 2 of 4 MLP networks in
  the first paper run still ended at α = 0. With 150 iterations those two
  networks reach the ideal estimate to 0.2–0.3 CRB (section 2).
* **Networks over-fit a fixed collocation set**, and a second-order optimiser
  does it quickly. This invalidated the first paper run at ρ ≥ 0.5 (section 2).
  A training loss below the closed-form ideal value is the signature.
* **Adam is slow.** After 3000 steps it is more than 30 CRB from the ideal
  estimate. After 20 000 steps (10 minutes; `results/pinn_vs_ideal/extra_adam20k/`)
  it is still 2.6 to 9.1 CRB short and α is still rising. Levenberg–Marquardt
  is within 0.1 CRB after 3 minutes on the same data. At the 60 000 steps of the
  `paper` preset Adam is still 0.6–3.3 CRB short for the plain MLP, and 80 000
  steps in `adaptive_weights` leave the same gap.
* **Gradient-norm loss balancing moves the weights towards the biased regime.**
  In the smoke run (two data sets, 3000 Adam steps) it ended at ρ ≈ 0.87. The
  `paper` run (below) puts it at ρ ≈ 0.93, close to the onset of the bias.

### 4. Loss balancing (`results/adaptive_weights/paper/`)

16 data sets, 80 000 Adam steps, five weighting schemes, 5.1 hours. ρ_eff is
the ratio the scheme settles on, read back from the loss weights. The tree
column is what the closed form predicts at that ρ; the PINN column is what the
network actually reached.

| scheme | ρ_eff (median) | (PINN − MLE)/CRB | tree prediction |
|---|---:|---:|---:|
| equal | 0.084 | −1.88 | +0.01 |
| data × 10 | 0.264 | −0.54 | +0.08 |
| data × 100 | 0.836 | −0.72 | −0.34 |
| data × 1000 | 2.642 | −5.26 | −4.28 |
| gradient norm | 0.932 | −0.89 | −0.42 |

Equal weights sit at ρ ≈ 0.08, where the ideal estimate is the MLE; multiplying
the data weight by 1000 walks ρ to 2.6, deep into the biased regime, and the
estimate moves with it. Gradient-norm balancing lands at ρ ≈ 0.93 on its own,
just below the onset of the bias. The ρ values are a property of the loss
weights and do not need a converged network, but the PINN column does: at
80 000 Adam steps every scheme is short of the tree prediction, by 0.4–1.9 CRB
except data × 1000, which is 1.0 CRB short of a much larger bias.

### 5. Forward problem (`results/forward_benchmark/paper/`)

1D and 2D, 5 seeds each, RTX 3050. Relative L² error is the mean over seeds.

| dim | recipe | relative L² error | time (5 seeds) |
|---|---|---:|---:|
| 1D | legacy: soft constraints, Adam, 40 000 steps | 8.8e-3 | 21 min |
| 1D | modern: exact constraints, Fourier features, causal weights, Adam | 8.1e-4 | 16 min |
| 1D | exact constraints + Levenberg–Marquardt, 500 iterations | **1.3e-4** | **2.3 min** |
| 2D | legacy: soft constraints, Adam, 40 000 steps | 5.0e-2 | 23 min |
| 2D | modern: exact constraints, Fourier features, causal weights, Adam | 1.6e-2 | 24 min |
| 2D | exact constraints + Levenberg–Marquardt, 500 iterations | **8.6e-3** | **1.9 min** |

Levenberg–Marquardt is 7–12 times faster than the Adam recipes. Its error is
6.5 and 70 times smaller in 1D, and 1.8 and 5.8 times smaller in 2D. The
exact-constraint recipes also beat the soft-constraint legacy recipe, so the
ordering is not just about the optimiser. The spread over seeds is large for
Adam (2D modern: 3.3e-3 to 5.3e-2). 3D is in the `paper` preset and was not
run.

## Status

| experiment | what it does | `quick` | `paper` |
|---|---|---|---|
| `bias_vs_weight` | bias, spread, coverage vs ρ, four designs | run (9 s) | run (15 min) |
| `misspecification` | six worlds, all estimators | run (30 s) | run (9 min) |
| `uv_divergence` | cut-off dependence, d = 1, 2, 3 | run (6 s) | run (3 min) |
| `pinn_vs_ideal` | trained PINN vs closed form, LM and Adam | run with the fix (3 min) | run with the fix (1.4 h) |
| `pinn_ensemble` | ensemble of PINNs vs predicted bias and spread | run with the fix (2.5 min) | run with the fix (29 min) |
| `adaptive_weights` | which ρ loss balancing ends up at | run (4 min) | run (5.1 h) |
| `forward_benchmark` | forward solve, three recipes, 1D–3D | run, 1D only | run, 1D and 2D |

The `quick` runs of `pinn_vs_ideal` and `pinn_ensemble` were produced on a
2-core CPU sandbox (4 GB of RAM, no GPU) with the current code. Everything
else, the theory included, was produced on a Ryzen 5 5600H with an RTX 3050
Laptop GPU (4 GB), `torch 2.5.1+cu121`, `float32`; the times are for the
machine that made the run (`extra_adam20k` is an older sandbox run). The
theory `paper` results agree with the earlier sandbox results to better than
1e-10.

The default dtype is `float32`; `float64` is still accepted everywhere
(`dtype=torch.float64`). Whether single precision limits Levenberg–Marquardt
at ρ ≥ 1 has not been tested: the one comparison attempted ran out of memory
on the sandbox. The earlier GPU/CPU disagreement (+1.14 against +0.30 CRB) was
measured on over-fitting networks with a fixed point set, where the endpoint
depended on which points the network happened to see; resampling removes that
sensitivity, but `float64` has not been run at the paper preset.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick the wheel for your driver
pip install -r requirements.txt
pip install -e .

python -m pytest -q                              # checks of theory and derivatives
python -m idealpinn list
python -m idealpinn all --preset quick --force   # smoke run of everything
python -m idealpinn all --preset paper --only theory --force
python -m idealpinn run pinn_vs_ideal --preset paper
```

`all` skips any experiment that already has results, and the repository ships
reference results, so `--force` is needed to rerun them on your machine.

Outputs go to `results/<experiment>/<preset>/` (`results.json`,
`run_info.json` with the full configuration and environment, figures).
Any preset entry can be overridden: `--set n_datasets=16 group_size=4`.

Step-by-step instructions for an AI agent, including what to do on
out-of-memory and what to report back: [`AGENTS.md`](AGENTS.md).

## Limitations and open questions

* **Linear PDE, one scalar parameter, simple geometry.** The closed form
  relies on linearity. For non-linear PDEs the same construction is only a
  Laplace approximation.
* **The network check is small and 1D.** The `paper` runs use 1298-parameter
  networks on 16 and 64 data sets. "Trained PINNs follow the tree-level
  estimator" is now supported at ρ = 0.1, 0.5 and 1: in the ensemble the rms
  deviation from the closed form on the same data is 0.05, 0.07 and 0.26 CRB
  with correlation 1.00, and the shift from the MLE at ρ = 1 is −0.89 CRB
  against −1.14 for the closed form on the same data. It is not complete
  agreement: the networks end 7–27 % above the ideal loss and are displaced
  towards the MLE by a constant +0.25 CRB at ρ = 1 (+0.06 at ρ = 0.5). At
  ρ = 1, on 16 data sets, 1 800 instead of 600 iterations and width 48 instead
  of 24 each remove about a third of that offset, and both together leave
  +0.09 ± 0.03 CRB, 8 % of the shift being reproduced. So it shrinks as the
  network approximation improves, but it has not been shown to vanish, the
  scatter between networks grows with the width, and no quantitative law for
  it has been established. It is half as large with Fourier features. The
  offset study is at ρ = 1 only, with one initial seed per network.
* **Collocation over-fitting is diagnosed and fixed, not fully quantified.**
  With a fixed point set the networks undercut the continuum loss and their α
  moves by 1–14 CRB. Resampling at every iteration removed it in all 224 LM
  networks of the reruns: none has a fresh-point loss more than 27 % above the
  ideal value, none is below it, and training and fresh-point losses agree to
  about 1 % (3 % for Fourier features at ρ = 2). Not done: a sweep over
  `n_colloc`, and a check of how much of the remaining 2–27 % excess
  loss is unfinished training and how much is the network's limited ability to
  represent the ideal field, whose residual has integrable singularities at the
  sensor locations.
* **Scan range.** Estimates are found on a grid of ±14 CRB around the truth.
  Rows marked "scan edge" (or `edge > 0.02`) are bounds, not values.
* **Novelty.** That soft-constrained PINN parameter estimates are biased is
  known, and so is the field-theory/kernel reading of the PINN loss (see
  references in `docs/THEORY.md`). What may be new is the closed-form
  estimator with its frequentist properties against the Cramér–Rao bound, the
  identification of ρ, the certification of training by the ideal loss value,
  and the resolution dependence for d ≥ 2. The literature search behind this
  was done from abstracts and summaries, not full texts. A proper search
  is needed before claiming any of it in a paper, in particular against the
  work of Alberts & Bilionis and of Doumèche, Bach, Biau & Boyer.
* **No classical baseline beyond the MLE** (which is the classical baseline
  for this problem, since the forward solution is known in closed form). BiLO
  and Bayesian PINNs are not implemented; `profiled` is the closed-form
  counterpart of a bilevel outer loss with a soft inner fit, not BiLO itself.

## Repository layout

```
idealpinn/exact/        closed-form theory: spectral solution, kernel, estimators, studies
idealpinn/nn/           PyTorch PINNs: analytic-derivative MLP, Levenberg–Marquardt, Adam
idealpinn/experiments/  seven experiments, each with quick and paper presets
tests/                  18 tests, incl. brute-force and Monte-Carlo checks of the formulas
docs/THEORY.md          definitions, derivations, references
results/                reference outputs from the development machine
legacy/                 the original 2025 TensorFlow project (forward PINNs, 1D–3D)
AGENTS.md               run book
```

## Licence

MIT, see `LICENSE`.
