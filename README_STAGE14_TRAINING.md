# Stage 14 training: upstream-informed independent HIP implementation

## Provenance

Reviewed Flash4DGS upstream at [f7fb06749a4bed65e61614422fa6e565e253f08f](https://github.com/BinCVER/Flash4DGS/tree/f7fb06749a4bed65e61614422fa6e565e253f08f). Root LICENSE is Apache-2.0; the InstantGS-derived rasterizer also has its own Apache-2.0 license. CUDA and external fused-SSIM dependencies retain separate upstream requirements. We independently implemented ideas from this release: dense first-timestamp calibration-only MVS, KNN seed radius, uint8 pinned uploads, and fused photometric/optimizer operations. No upstream code was copied or vendored. This is not a legally certified clean-room process. No noncommercial dataset, derived point cloud, or official weight is shipped.

## Implementation

- stage14_initialization.py: only train cameras 01–20 at time zero; independent calibrated MVS/SIFT and plane sweep, voxel deduplication, 300k cap. stage14_match_temporal.py, stage14_density_init.py, stage14_reference_recipe_init.py create controlled candidate seeds. D has isotropic scale from sqrt(mean squared distance of spatial 3 nearest neighbors), inherited temporal-center multiset and opacity 0.3.
- stage14_loss.hip / stage14_loss.py: FP32 LDS-tiled 7×7 box-window SSIM statistics and analytic adjoint plus L1. Preserves Stage13's 0.8 L1 + 0.2 (1−SSIM); not a claim that our loss matches upstream's different SSIM kernel.
- stage14_adam.hip / stage14_adam.py: per-active-point fused Adam across active SH prefix, same clipping, moments, per-point bias correction/counters. Scatter accumulation retained in PyTorch.
- stage14_train.py, stage14_full_train.py: pinned uint8 upload ring with per-buffer event protection, deferred metric synchronization, cached full-image coordinate grid and SH row count. The Stage13 HIP rasterizer remains per-view, not upstream CUDA batch renderer. Native Adam optional and gated.
- stage14_pilot.py and stage14_followup.py: fixed 250-step pilot arms; stage14_full_supervisor.py selects maximum gain-free train-validation PSNR without using cam00. stage14_evaluate.py refuses held-out evaluation without 7,000 completed steps.

## Validation (Ryzen AI Max+ 395 / gfx1151, PyTorch 2.15 / ROCm SDK 10.2)

Full 1352×1014 random FP32 loss+gradient: 23.607→4.928 ms (4.79×), absolute loss difference zero, relative gradient L2 2.421e−7. Correlated image: 24.193→4.943 ms (4.89×), abs loss 1.86e−9, relative gradient L2 3.622e−7. Tiny flat 17×19 (cancellation-sensitive): abs difference 1.667e−6, relative gradient 1.022e−4. These microbenchmarks are synchronized and not end-to-end or RTX claims.

Native Adam synthetic 50k points, 4 views × 12k active IDs, SH rows 4, 5 updates: 7.2713→1.5279 ms (4.76×); worst parameter difference 4.768e−7, first moment 2.910e−10, second moment 4.547e−12, counters exact. Actual matching 60-step 615k control: prior reference path median 0.28738s, native loss+upload ring+native Adam 0.12657s (2.27×). Raw train-validation PSNR 16.7502848 vs 16.7502865 dB; respective recent MSE .0225378163 and .0225378091. Short-run gates, not guarantees for long training.

250-step pilots (DC-only prior to scheduled SH growth; 4 full 1352×1014 views per step, same reference Adam, schedules fixed to 7000 steps, same training-side validation cameras; no cam00):

| Arm | Initial pts | Seed | Raw PSNR | Median s/step |
|---|---:|---|---:|---:|
| A | 615,000 | Stage13 spatial-temporal | 20.3473 | .17318 |
| B | 300,000 | A deterministic subset | 16.7972 | .11562 |
| C | 300,000 | First-frame MVS; B temporal multiset, old ray scale | 12.2917 | .09936 |
| D | 300,000 | C + spatial isotropic KNN3 | **21.4062** | **.11211** |
| E | 300,000 | C + active-time KNN3 | 20.8647 | .14674 |
| F | 300,000 | D + uniform temporal centers / opacity .1 | 16.4212 | .10692 |

D was selected (+1.059 dB vs A, 51.2% fewer initial points, 35.3% lower median step time). Simple downsampling and unadapted first-frame sampling fail the quality criterion. A validation-winning pilot is not proof of held-out quality. Full D native-Adam run with original Stage13 schedule and checkpoints completed; final metrics below.

## Reproduction

From the independent research checkout with rights-cleared local data and Stage13 dependencies already prepared:

    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared stage14_loss.hip -o stage14_loss.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared stage14_adam.hip -o stage14_adam.dll
    python stage14_loss.py
    python stage14_initialization.py
    python stage14_match_temporal.py
    python stage14_density_init.py
    python stage14_reference_recipe_init.py
    python stage14_pilot.py
    python stage14_followup.py
    python stage14_full_supervisor.py

Do not overwrite Stage13 or start duplicate GPU processes; the full controller uses exclusive output names. See the source for dataset placement and existing native HIP rasterizer prerequisites. Only aggregate metrics are public.

Reproducible input conventions: place local uint8 arrays (300 frames × 1014 × 1352 × RGB) and calibration_train.npz in research_data_neu3d/sear_steak_stage4_fullres relative to the checkout, using Stage4/Stage13 preparation and the Stage13 initial_model.npz under outputs/stage13_paper_fresh. The held-out cam00 is excluded by the Rig assertion; training cameras 01–20 use validation/probe random seed 611; the 40 reserved pairs are excluded from optimizer sampling (Stage13 full-image seed 13337 + step*31, distinct camera-time pairs). Stage14 initializer seed 14014, temporal matching seed 1414, training torch seed 1304, same 7000-step schedule for all. D initial scale bounded to [sqrt(1e-7), 0.15], off-diagonal Cholesky coefficients zero; median scale .01932758. Loss native gate abs <3e-6 and relative gradient L2 <3e-3; Adam gate real pilot absolute PSNR delta <=.02dB, recent MSE delta <=1e-5, native synthetic step time <95% of reference.

The fast-training upstream fused-ssim dependency is MIT-licensed at pinned commit 1272e21a282342e89537159e4bad508b19b34157. It is a reference only and is not imported, vendored, or copied here. Our equivalent-to-Stage13 native box SSIM implementation has different explicit semantics.

A targeted synthetic state-transition regression (stage14_adam_transition_test.py, requires GPU after native build) exercises the production Fresh.split_joint and mask operations, reference versus fused Adam, SH-prefix growth, exact checkpoint reload, and separate camera gain Adam state preservation. Run it only when no training/evaluation is using the device.

Checkpoint policy: Stage13 could restart with freshly initialized camera gain Adam moments if gain_adam.npz was absent (recorded in its resume history), and initialized temporal scores to zero on resume. Stage14 requires gain_adam.npz and time_score_local.npz when resuming; saves gain Adam step, exp_avg and exp_avg_sq alongside gain values and Gaussian optimizer state. It rejects incompatible optimizer/schedule/initialization settings and mismatched checkpoint steps. The targeted test exercises exact resumed-versus-uninterrupted gain and Gaussian updates.

## Full selected D result

Completed 7,000 full-view updates; elapsed 2036.82s, median step 0.317505s. Best gain-free train-validation PSNR 28.154801 dB at step 7000, 439472 points. Final holdout cam00 all 300 frames: 30.913638 dB. Exact renderer parity: {'frames': 300, 'max_delta': 0.0, 'max_rmse': 0.0, 'quality_pass': True}. Synchronized timing and throughput fields below (unmodified from evaluation).

    {"passes": 4, "discard_first": 11, "frames_included": 1156, "e2e_fps": 596.9345551626654, "gpu_stream_fps": 653.4110156483699, "e2e_per_pass_fps": [599.016121202725, 586.3937575239494, 605.026788660165, 597.6072549934325], "gpu_stream_per_pass_fps": [656.594492606647, 645.8420965943302, 658.1533364115435, 653.1925194488086], "median_pairs": 491820.0}

Synthetic transition/checkpoint regression: passed. Full numerical tolerances and results, source hashes, and held-out timing are in reports/stage14_training_summary.json.

### Comparison with Stage13 independent fresh training

The Stage13 fresh run completed 7,000 steps in 2,780.9504s, held-out PSNR 31.076220 dB, 569.8293 GPU FPS / 525.7981 synchronous end-to-end FPS, 754,500 points. Stage14 completes in 2,036.8156s (-26.76% wall time / 1.365× speed), held-out PSNR 30.913638 dB (-0.16258 dB), 653.4110 GPU FPS (+14.67%) / 596.9346 end-to-end FPS (+13.53%), 439,472 points (-41.75%). Both used the same held-out 300 frames and existing indexed renderer. Stage14's six-arm short pilot quality improvement did NOT translate to better full-run held-out PSNR. The new training speed and inference speed/size trade-off are validated, but Stage13 quality-first/refit models remain available; no claim of reproduced paper-level quality, and no replacement of prior checkpoints. Stage14 remains a separate variant.

The state transition regression passed: original vs fused update after split/prune max parameter delta 2.981e-8, first moment delta 4.657e-10, second moment delta 1.819e-12, counters exact. Save/reload and next update for uninterrupted vs resumed fused were bitwise identical for all checked parameters and optimizer moments/counters; camera gain and its Adam moments/step also exact. Inactive IDs, active SH prefix, child/parent reset and row remapping checked.

### Separate bounded gain-free quality refit (rejected)

Fixed topology, SH levels and temporal sigma for 1,500 additional steps, no camera gains; low-LR native Adam and fused FP32 loss plus 0.25 MSE. Training optimizer deliberately reset as this was a new refinement trial, not checkpoint continuity. Train-only test required gain-free PSNR improvement >=0.15 dB and synchronous train FPS >=530, then one held-out evaluation if eligible. No held-out-driven tuning.

| Step | Raw train PSNR dB | Sync train FPS | Eligible |
|---:|---:|---:|:---|
| 0 | 28.154801 | 493.297 | baseline |
| 250 | 28.278030 | 512.859 | False |
| 500 | 28.335029 | 515.936 | False |
| 750 | 28.390455 | 494.490 | False |
| 1000 | 28.430163 | 478.896 | False |
| 1250 | 28.440692 | 532.982 | True |
| 1500 | 28.474277 | 504.841 | False |

Executed 1500 steps in 489.774s. Selected step 1250 only by frozen train gate. Raw train improvement 0.285891 dB did not transfer to heldout: 30.913380 dB (delta -0.000258 dB), 538.152 GPU FPS / 489.008 sync FPS, exact renderer parity. Rejected against +0.05 dB held-out improvement and >500 sync FPS gates. GPU timing varies between sessions; this failed gate is observed, not proof of an intrinsic speed regression. Previous Stage14 full and Stage13 quality-first models remain preserved. Aggregate only: reports/stage14_gainfree_refit_summary.json. Source: stage14_gainfree_refit.py. No further candidate selection or holdout runs.

**Source hash note:** Aggregate reports preserve measured worktree source hashes and additionally record the LF-normalized published source hashes (line endings and trailing blank lines only).
