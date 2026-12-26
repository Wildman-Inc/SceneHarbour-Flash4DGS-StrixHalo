# Stage 10 — camera-coherent angular SH cache

The independent renderer evaluates angular SH repeatedly even when camera position is fixed. Cache the three RGB angular sums per point (DC/spatial; first and second temporal cosine bands) in FP32. Evaluate temporal cosines, marginal, geometry, binning, sorting and rasterization every frame. No rendered image/frame cache. The cache is rebuilt on camera-position changes; construct a new renderer when model data change. Use the existing indexed path for a continuously moving camera. This is a **fixed-position playback optimization, not a general interactive camera throughput claim**.

```powershell
hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_official_cps_cached.hip -o rdna_official_cps_cached.dll
python -u stage10_camera_cache.py
python -u stage10_camera_cache.py --name stage10_stage6_control --models stage6_finetune_2k
```

Stage 6 practical-control, Stage 7 highest measured holdout PSNR, and Stage 8 train-selected models were measured without further training. Each cache variant first passes all 300 train cam01 frames for output parity, and then is measured in four passes (discard 11 frames each). Only definite train-side speed gain permits held-out evaluation. Cache setup is reported separately. The held-out timing control is remeasured in the same session rather than using historical speed, due to device performance variability.

| Model | Cam00 PSNR | Baseline GPU FPS (same session) | Cached GPU FPS | Cached E2E FPS |
|---|---:|---:|---:|---:|
| Stage 6 | 32.6011 | 343.43 | 402.91 | 367.74 |
| Stage 7 | 32.6836 | 296.38 | 361.22 | 333.70 |
| Stage 8 | 32.5006 | 278.32 | 354.54 | 324.20 |

All 300 held-out frames pass FP32 parity, max difference about 3.58e-7. Preserve the original rendering path for moving cameras; measured rebuild-every-frame throughput falls rather than rises. Stage 6 reaches 491.08 GPU FPS on train cam01 (one pass 500.42, not the average or held-out result). The joint 34.13 dB / 500 GPU FPS goal is not attained.

[Full aggregate evidence](reports/evidence/stage10/summary.json); [Japanese report](RESULTS_STAGE10_JA.md). Raw noncommercial data or model weights are not distributed.
