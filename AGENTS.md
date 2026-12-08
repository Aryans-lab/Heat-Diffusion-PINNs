# Instructions for an AI coding agent (or a human in a hurry)

Goal: reproduce every result of this repository on the owner's PC
(Ryzen 5 5600H, 16 GB RAM, RTX 3050 4 GB) and leave the outputs in `results/`.
Work through the steps in order. Do not skip the checks. Do not edit source
files to make a check pass; report the failure instead.

## 0. Rules

* Run exactly one experiment at a time (GPU memory is 4 GB).
* Never change numbers in `PRESETS` and then report the run as the "paper"
  preset. If something must be reduced, use `--set key=value` and say so; the
  override is recorded in `run_info.json`.
* All commands are run from the repository root with the virtual environment
  active.
* If a step fails, stop, copy the last 40 lines of output, and report.

## 1. Environment

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/WSL:  source .venv/bin/activate
python -m pip install --upgrade pip
# PyTorch with CUDA (choose the index URL that pytorch.org gives for the installed driver):
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

Expected: the last line prints `True` and the GPU name. If it prints `False`
everything still runs, on the CPU, several times slower. Say so in the report.

## 2. Tests (under a minute)

```bash
python -m pytest -q
```

Expected: all tests pass. These include independent checks of the closed-form
theory (brute-force minimisation, direct stochastic simulation) and of the
network derivatives.

## 3. Smoke run (about 15–25 minutes on the CPU, less with a GPU)

```bash
python -m idealpinn all --preset quick --force
```

`--force` is required: the repository ships reference results from the
development machine, and without it every experiment that already has a
`run_info.json` is skipped.

Expected: no line says `already done, skipping`, the final line is
`=== summary: all experiments finished`, and each
`results/<experiment>/quick/` holds `results.json`, `run_info.json` and at
least one `.png`.

## 4. Full runs

Theory (CPU only, about 20 minutes in total):

```bash
python -m idealpinn all --preset paper --only theory --force
```

Neural, one at a time, in this order (the first is the most important):

```bash
python -m idealpinn run pinn_vs_ideal     --preset paper
python -m idealpinn run pinn_ensemble     --preset paper
python -m idealpinn run adaptive_weights  --preset paper
python -m idealpinn run forward_benchmark --preset paper
```

Times on an RTX 3050 Laptop (4 GB), float32: `pinn_vs_ideal` 1.5 h,
`pinn_ensemble` 30 min, `adaptive_weights` 5.1 h, `forward_benchmark` 1.5 h
(1D and 2D). Every run prints progress with elapsed seconds.

**The rerun is done.** The committed `paper` results of the first two were made
with a fixed collocation set and were over-fitted at ρ ≥ 0.5 (README, section
2). Both were rerun with the presets that draw new points at every
Levenberg–Marquardt iteration (`resample_every=1`), `pinn_vs_ideal` with a
150-iteration α warm-up: `pinn_vs_ideal` 4 997 s, `pinn_ensemble` 1 749 s on
`eb4dafb`. In the ensemble the estimate now tracks the closed-form estimate
data set by data set (correlation 1.00; rms 0.05 / 0.07 / 0.26 CRB at
ρ = 0.1 / 0.5 / 1). Do not pass `--set resample_every=0`; that reproduces the
over-fitted run.

**Answered: both changes together reduce the offset further.** A 2 × 2 table
at ρ = 1 on the first 16 data sets of the ensemble (first row: the `paper` run
on the same 16 data sets):

| run | offset | rms(PINN−tree) | fresh loss / ideal |
|---|---:|---:|---:|
| `paper`, 600 iterations, width 24 | +0.241 ± 0.021 | 0.253 | 1.122 |
| `offset_iters1800`, 1 800 iterations, width 24 | +0.156 ± 0.015 | 0.166 | 1.091 |
| `offset_width48`, 600 iterations, width 48 | +0.150 ± 0.030 | 0.191 | 1.109 |
| `offset_width48_iters1800`, 1 800 iterations, width 48 | **+0.094 ± 0.033** | **0.160** | **1.087** |

Each single change removes about a third of the offset (paired: −0.085 ± 0.021
and −0.090 ± 0.023 CRB). The two together remove −0.147 ± 0.028, slightly
less than the sum of the two (−0.175) and consistent with it, reaching
+0.094 ± 0.033 CRB and 92 % of the predicted shift, with the loss 8.7 % above
the ideal value. The offset is smaller, not gone, and the scatter between
networks is larger at width 48 (README, section 2). All neural runs planned
for the paper are done.

```bash
python -m idealpinn run pinn_ensemble --preset paper --set "rhos=[1.0]" n_datasets=16 width=48 lm_iters=1800 group_size=2 --out results/pinn_ensemble/offset_width48_iters1800
```

Took 3 919 s (~65 min) on the RTX 3050.

The earlier runs were:

```bash
python -m idealpinn run pinn_ensemble --preset paper --set "rhos=[1.0]" n_datasets=16 lm_iters=1800 --out results/pinn_ensemble/offset_iters1800
python -m idealpinn run pinn_ensemble --preset paper --set "rhos=[1.0]" n_datasets=16 width=48 group_size=2 --out results/pinn_ensemble/offset_width48
```

`group_size=2` fits in 4 GB (1 393 MiB used); the runs took 549 s and 1 335 s.

`python -m idealpinn all` skips experiments that already have a
`run_info.json` (including the shipped reference results); `--force` reruns
them. `python -m idealpinn run <experiment>` never skips.

### If the GPU runs out of memory

Lower the number of networks trained together, nothing else:

```bash
python -m idealpinn run pinn_ensemble --preset paper --set group_size=4
```

`group_size` changes speed and memory only, not the result.

### If a run is too slow

Allowed reductions, in order of preference, each to be reported:
`n_datasets` (ensemble size), then `n_seeds`, then `dims=[1,2]` for
`forward_benchmark`. Do not reduce `lm_iters`, `adam_steps` or `n_colloc`
without saying that convergence is then not guaranteed.

## 5. What to report back

For each experiment: wall time (`seconds` in `run_info.json`), device, any
`--set` overrides, and the lines of console output that start with four
spaces (they are the result summaries). For `pinn_vs_ideal` and
`pinn_ensemble` quote the `(PINN - tree)/CRB` numbers verbatim, with the
`largest |.|` and both `loss/ideal` values (training points and fresh
points). For `pinn_ensemble` also report the line `by fresh-point
loss/ideal`, how many networks were certified at each ρ, and both the
all-network and the certified-only lines.

Flag, do not hide:

* any estimator with `edge > 0.02` (the estimate left the scan range; the
  number is a bound, not a value);
* `(PINN - tree)/CRB` larger than about 0.5 in magnitude (network not
  converged to the predicted estimator);
* a `loss/ideal` below 0.98 on the training points, or a fresh-point value
  more than 1.5 times the training-point value (collocation over-fitting);
* a mean `(PINN - tree)/CRB` that hides a large `largest |.|`: report the
  individual networks, not only the mean;
* Adam runs whose α is still moving at the last step.

## 6. Layout

```
idealpinn/exact/        closed-form theory (NumPy)
idealpinn/nn/           PINNs (PyTorch): model, Levenberg–Marquardt, Adam
idealpinn/experiments/  one module per experiment: PRESETS, run(), plot()
tests/                  pytest suite
docs/THEORY.md          definitions and derivations
results/                outputs (committed reference runs from the development machine)
legacy/                 the original 2025 TensorFlow project, kept for reference
```
