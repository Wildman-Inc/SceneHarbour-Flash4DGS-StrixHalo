# Stage18 exact inference dispatch experiment

The final Stage18 779,726-point model remains frozen. The selected dispatch performs the same native projection, rectangle count, inclusive prefix scan, compact-ellipse tile hit tests, full packed key writes and 16x16 FP32 composition. Because prefix emit visits source slots in increasing order, the stable rocPRIM radix sort can skip the lowest 20 slot-ID bits. Sorting bits [20,64) preserves exact full-key order including depth ties. This optimization cannot be applied to wave-atomic emission, which has no global stable source order. Mode 4 is the separate exact dispatch; existing renderer is unchanged.

Build:
```powershell
hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared stage18_inference_dispatch.hip -o stage18_inference_dispatch.dll
python stage18_inference_dispatch.py --initial # rejected initial screen
python stage18_inference_dispatch.py # follow-up selection on training-camera path
python stage18_inference_dispatch.py --holdout # only frozen selected configuration
```

All frame times include full render and a synchronized GPU completion. CUDA/ROCm-event timing is a separate measurement. In the existing benchmark implementation, event-wall includes event recording/synchronization and host dispatch; it is specifically not silently replaced by plain synchronized wall time. No frame rendering, sorting, projection, or composition was precomputed, and no change was made to resolution, 128 temporal bins, cutoff, model, or quality. GPU buffers, asset/index construction and sort/scan scratch are allocated outside timed frames, as in the prior steady-state baseline.

## Results (Strix Halo gfx1151, 1352x1014)

First screening on 37 reserved training timestamps, fixed and moving training-camera poses:
- Native one-call full-key prefix dispatch: bit-exact but -1.35% fixed / -1.57% moving synchronized, rejected.
- Native compact-wave modes 1/2: real-model differences (up to .00408 RGB; key-count mismatch), rejected regardless of synthetic passes. These remain diagnostic modes only, not suitable for release.
- Stable radix prefix 20..63 with original blend mode 0: +4.56% fixed / +5.83% moving screening; selected before held-out camera access. Synthetic 257 equal-depth source slots, three repetitions and forced capacity overflow recovery pass. Mode 4 + alternative blend and noncompact wave candidate were screened but not selected.

Paired/interleaved full passes (4x289 frames after first 11 discarded; alternate order; 1 s warmup each):
| Camera workload | Metric | Original | Candidate | Relative |
|---|---|---:|---:|---:|
| Train fixed | Plain synchronized FPS |401.306|414.476|+3.28%|
| Train fixed | GPU stream FPS |442.346|462.793|+4.62%|
| Train fixed | Event wall FPS |405.255|413.036|+1.92%|
| Train moving | Plain synchronized FPS |396.660|406.777|+2.55%|
| Train moving | GPU stream FPS |434.751|459.407|+5.67%|
| Train moving | Event wall FPS |398.968|412.653|+3.43%|
| cam00 fixed | Plain synchronized FPS |467.349|475.772|+1.80%|
| cam00 fixed | GPU stream FPS |458.917|488.749|+6.50%|
| cam00 fixed | Event wall FPS |420.917|437.299|+3.89%|
| cam00 moving | Plain synchronized FPS |412.394|427.297|+3.61%|
| cam00 moving | GPU stream FPS |458.676|484.416|+5.61%|
| cam00 moving | Event wall FPS |419.698|434.328|+3.49%|

Held-out exact parity: 300 fixed + 300 continuously moving frames, max RGB delta 0, RMSE 0, all valid packed keys (ID/depth/tile) exact. Ground-truth images were not read in this inference-only experiment. Fixed camera therefore inherits the frozen Stage18 model's already measured 34.0279033 dB RGB-float mean frame PSNR (34.01377 RGB8). Moving-camera PSNR was not evaluated and is not claimed.

Median reserved pairs cam00 fixed 626,041 / moving 635,073, unchanged. Plain synchronized p95 cam00 fixed 2.529→2.468ms, moving 2.762→2.614ms.

Absolute timing drift was substantial: cam00 fixed candidate plain per-pass FPS 504.13,501.94,463.71,439.56; baseline 484.67,484.48,483.84,422.87. Only the benchmark Python showed >2% GPU activity during observed counter samples, but cause of drift was not established. The preceding published Stage18 baseline 524.607 GPU / 488.942 event-wall FPS was obtained in a different run; it is preserved, not multiplied by relative improvement or replaced by these lower absolute figures. **Sustained 500 synchronized FPS was not achieved.** The exact optimization is an optional validated relative improvement under paired conditions; it must not be described as 500 FPS sustained or a universal speed increase.
