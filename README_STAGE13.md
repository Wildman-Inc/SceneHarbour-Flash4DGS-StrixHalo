# Stage 13 — native full-image training and independent paper-inspired reconstruction

Stage 13 extends the independent implementation with a differentiable HIP full-image tile rasterizer for gfx1151. It is inspired by Flash4DGS Appendix C.1 and Algorithm 1 ([paper](https://arxiv.org/html/2612.30011v1)); it is not a reproduction of the authors' CUDA trainer or a legally isolated clean room. No author checkpoint is used for training, initialization, distillation or selection. The official Sear Steak checkpoint is a numerical reference only. The dataset and derivatives remain local under their applicable noncommercial terms.

## Reproduce locally

Use the same local Sear Steak 1352×1014 dataset, train-only MVS initialization and environment as the preceding stages. See the existing setup and dataset licensing notes. Build the native rasterizer with HIP/ROCm (tested on Windows, TheRock 10.2, HIP 7.17.26434, PyTorch 2.15+rocm10.2, gfx1151).

```powershell
hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_train_raster.hip -o rdna_train_raster.dll
python -u stage13_native_raster.py
# Preflight requires the local independent Stage 6 best model.
python -u stage13_preflight.py
python -u stage13_paper_train.py --name stage13_paper_pilot --steps 10 --pilot
python -u stage13_paper_train.py --name stage13_paper_fresh --steps 7000
# If deliberately resuming from an existing local run, use a new output name:
python -u stage13_paper_train.py --name stage13_paper_fresh_resumed --steps 7000 --resume outputs/stage13_paper_fresh/resume_state.npz
python -u stage13_native_refit.py --name stage13_native_refit --source stage12_adaptive_sh_static --steps 2000
# Refit the actual completed fresh run (this experiment used stage13_paper_fresh_resume2).
python -u stage13_native_refit.py --name stage13_fresh_refit --source stage13_paper_fresh_resumed --steps 2000
python -u stage13_evaluate.py --run stage13_fresh_refit
python -u stage13_evaluate.py --run stage13_native_refit
python -u stage13_evaluate.py --run stage13_fresh_refit --candidate best_fast.npz --evaluation evaluation_fast
python -u stage10_camera_cache.py --name stage13_cache_eval --models stage13_native_refit stage13_fresh_refit
```

Do not resume into an existing output directory. Preflight/pilot validate synthetic gradients and real training views before a full run. Choose candidates by training-side validation only; use the held-out camera solely for reporting. Stage 13 refit uses independent Stage 12 or independent fresh model and does not use camera gain.

## Implementation

- Native HIP tile count, exclusive offsets, packed pair emission, GPU radix sort and locally differentiable front-to-back alpha compositing; exact reverse transmittance derivative with wave reduction/atomic accumulation. Projection and grouped active SH gradients remain in PyTorch. Discrete support and sort order are frozen during differentiation.
- 615k independent MVS seed instances spread over time, initial time sigma 0.035 of clip, all temporal parameters trainable; DC-only start and sparse per-point Adam. Four full-resolution training images per iteration, no patch sampling in Stage 13.
- Drawn-only opacity decay (0.998, steps 500–3500). Joint space-time split, with an approximate covariance/mixture moment-preserving update and independent safety/point caps; camera/temporal visibility guard. A train-side tested final residual/opacity prune was rejected on all four trials; no aggressive pruning was applied.
- Zero-mean per-training-camera RGB log-gain for fresh training, never applied to held-out images. Sequential 8/2/2 disjoint probe/proposal/audit tests activate higher SH bands only after both checks pass; rejected proposals roll back exactly. 8 of 34 events accepted.
- Fresh training uses 7000 steps (38.39 billion pixel observations). A conservative memory-reservation guard stopped the first 2000 steps; one resume retained Gaussian Adam/step/score state and gains, but reset gain Adam moments once. Subsequent guard checks live allocation and free memory, and saves gain Adam state. Active duration 46.35 minutes (excludes interruption).
- Refit the two independent candidates for 2000 additional steps using all four full images and L1/SSIM + 0.25 MSE. Lower learning rate, fixed point topology, no camera gain; four verified SH expansion attempts. Same train-side validation controls. Fresh refit joint candidate: highest gain-free train PSNR among candidates at >=500 GPU FPS and no PSNR loss vs its measured baseline.

## Results — Sear Steak, held-out cam00, 300 frames at native resolution

Four passes of 289 measured frames (first 11 excluded), GPU stream and synchronous end-to-end FPS separate. The build/test setup is local, not published as weights or data.

| Model | PSNR dB | GPU FPS | Synchronous E2E FPS |
|---|---:|---:|---:|
| Official checkpoint, independent renderer (reference only) | 34.1299 | 504.48 | 472.04 |
| Stage 6 independent | 32.6011 | 365.45 | 343.61 |
| Stage 7 independent | 32.6836 | 324.80 | 310.53 |
| Stage 13 fresh, 7000 steps | 31.0762 | 569.83 | 525.80 |
| Stage 13 Stage 12 refit, 2000 steps | 32.6821 | 452.62 | 426.72 |
| Stage 13 fresh refit, train-selected joint candidate (step 2000) | 31.2828 | 529.71 | 475.81 |
| Stage 13 fresh refit, train-selected speed candidate (step 500) | 31.1788 | 529.25 | 475.52 |

The Stage 12 refit reaches near Stage 7 quality (difference 0.0015 dB) at 39.3% more GPU FPS in separate measured sessions. Fresh achieves the 500 GPU FPS speed target, but none of the independently trained models achieves 34.13 dB and 500 GPU FPS together. The native training raster passed synthetic forward/gradient tests and three full-view train parity checks. All held-out evaluations above for new Stage 13 candidates pass exact indexed/sentinel renderer parity.

The optional fixed-position angular cache was tested with both refits; it did not speed up held-out playback in those sessions (stage12 refit 411.43 → 409.91 GPU FPS, fresh refit 544.03 → 536.90 GPU FPS). Moving-camera rebuild is slower. Do not enable this cache unconditionally. Separate benchmark sessions vary with system/thermal state, and neither fixed-camera result nor GPU-stream timing is an XR frame-rate guarantee.

The remaining bottleneck is quality/coverage and opacity, not just kernel optimization: fresh temporal seeds and opacity decay generated many low-opacity but collectively important Gaussians. The four late prune candidates would lose 18–19 dB, so were all rejected. A future improvement should address point allocation, temporal coherence, opacity and train-side contribution-aware densification/pruning before another full quality-target attempt. The paper's reported RTX 4090 Sear Steak result (34.17 dB, 1930 FPS) and average 6.4-minute training are not achieved by this independent implementation. See [Japanese report](RESULTS_STAGE13_JA.md) and [aggregate evidence](reports/evidence/stage13/).
