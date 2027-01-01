# Stage23 — row-factorized native FP16 Vulkan compositor

2027-01-01, MS-S1 Max, Ryzen AI Max+ 395 / Radeon 8060S gfx1151, Vulkan SDK 1.4.370.0.

## Adopted optional fast path

Run with `--compose rowhalftfast` (32 shards). The existing default `--compose base` stays available for strict FP32 reproducibility. Stage23 is a measured approximate FP16 path rather than bit-identical replacement. Inputs are the original official Sear Steak CPS (SHA-256 99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077), 1352×1014, all 300 time steps, same camera/path and tile coverage as Stage21. No checkpoint or training changes.

- Factor the FP32 conic with Cholesky and evaluate in log2 opacity space: compute the factor once per splat, then store eight row-specific peak/offset/slope coefficient pairs in workgroup shared memory.
- Pack two successive splats into half2 and apply native FP16 FMA/exponential, retaining exact depth order. The best candidate uses a 64-splat batch, native half2 FMA and exp2, scaled FP16 transmittance and weights (T starts at 128), and FP32 RGB FMA.
- Replace redundant per-pixel bounding-box lookups with the alpha cutoff: for a positive-definite conic in exact arithmetic, alpha >= 1/255 implies the enclosing axis-aligned ellipse bounds. The FP16 variant can differ near the cutoff; this is a measured approximate path and remains opt-in. Pixels with closed transmittance stop consuming later splats.
- FP32 row factoring (same mathematical conic) and half2 with FP32 transmittance are separately selectable diagnostics. Projection, sort ties, tile capacity and C++ Zen5 active-list logic are retained.
- Based on the documented CUDA algorithm in [Flash4DGS Apache-2.0 revision 2e8404a](https://github.com/BinCVER/Flash4DGS/tree/2e8404a71f305029bb67240d541107ef3fcdf8d4), particularly rasterizer/csrc/rasterizer/tile_power.cuh and forward.cu. Its blending core credits [InstantGS e2a14b9](https://github.com/jonggul2/InstantGS/commit/e2a14b9). This GLSL implementation is independently expressed and does not copy their source. Attribution is not a claim of legal clean-room isolation.

## Fidelity (passed, all 600 RGB-float frames)

Local named-pipe comparisons against original CPS HIP mode4 ROCm10.4, 300 fixed held-out time steps and 300 continuous moving views. All pixels checked for finite values; identical model SHA/camera path and zero capacity overflow required. The approximate precision gate is held-out PSNR change <=0.01 dB, mean per-frame RGB RMSE <=0.0015, maximum per-frame RGB RMSE <=0.003, maximum single RGB component delta <=0.1; strict FP32 modes require mean <=0.00002 and max-frame <=0.0001. The half gate is explicit, not bit-equality.

| Metric | Fixed | Moving |
|---|---:|---:|
| HIP reference heldout PSNR | 34.12986255 dB | no GT |
| Stage23 PSNR | 34.12314581 dB | no GT |
| Stage23 - HIP PSNR | -0.00671674 dB | no GT |
| Mean frame RGB RMSE | 0.000235011 | 0.000235078 |
| Max frame RGB RMSE | 0.000239573 | 0.000251983 |
| Max RGB component difference | 0.034193754 | 0.063060313 |
| Count overflow | 0 | 0 |

## Timing

4 passes × 289 measured frames, 11 initial frames discarded per pass, one-second GPU warm-up, no image readback. Plain synchronized wall and event timestamps are separate.

| Backend | Fixed GPU | Fixed sync | Moving GPU | Moving sync |
|---|---:|---:|---:|---:|
| Stage20 Vulkan (prior) | 543.94 | 493.13 | — | — |
| ROCm10.4 HIP mode4 (Stage21 fresh comparison) | 570.87 | 508.55 | 498.36 | 487.85 |
| Stage21 Vulkan (prior) | 657.99 | 602.88 | 661.66 | 596.43 |
| **Stage23 FP16 row fast** | **727.88** | **667.03** | **733.43** | **665.10** |

Fixed events 648.05 wall FPS, moving events 661.28 wall FPS. GPU passes fixed 726.91/729.67/728.37/726.56, moving 734.42/733.45/731.78/734.09. Fixed GPU throughput +10.62% vs prior Stage21, +27.50% vs fresh ROCm10.4, and 2.067x initial official-CPS HIP v2 GPU-span 352.209 FPS (see Stage22 note for historical count/emit caveat). Fixed compose 0.66866 vs 0.81803 ms, -18.26%; projection 0.40091, sort 0.30429, total 1.37386 ms. The remaining compose fraction is ~48.7%.

RTX4090 reference 3704 FPS / 34.17 dB is the updated author number cited by the user. Original paper Sear Steak 1930 FPS / 34.17 dB. Latest author's synchronized wall benchmark is not equivalent to GPU timestamps; the stage23 synchronized wall ratio is 667.03/3704=18.0%. Peak FP32 ratio 29.7/82.6=35.96% gives an illustrative 1332 FPS goal, not a predicted bound. Stage23 GPU time reaches ~54.65% of that goal (synchronized time ~50.1%). Upstream FP16 blending, memory architecture, cache, sorting, and clock behavior make FP32 peak alone insufficient.

## Build and reproduce

Build using build_stage21_vulkan.ps1 -SdkPath C:/VulkanSDK/1.4.370.0. Use run_stage23_compare.ps1 -Data <directory containing locally obtained official cps_export.npz, cameras.json, heldout cam00_rgb_1352x1014.npy> to compare 300 fixed + 300 moving per mode against local ROCm 10.4. The expected model hashes and camera SHA checks are part of the original reader. GPU tests must run without unrelated workloads; no raw checkpoint/data/render images or compiled binaries are committed.

### Same-session controls and selection

| Mode | Fixed GPU | Fixed sync | Moving GPU | Moving sync | Fixed PSNR | Quality | Adopted |
|---|---:|---:|---:|---:|---:|---|---|
| base | 658.04 | 600.41 | 662.55 | 604.48 | 34.12986 | PASS | no |
| rowfp32 | 564.90 | 514.07 | 568.09 | 514.47 | 34.12986 | PASS | no |
| rowhalf64 | 600.36 | 547.91 | 603.75 | 549.04 | 34.12356 | PASS | no |
| rowhalftfast | 727.88 | 667.03 | 733.43 | 665.10 | 34.12315 | PASS | YES |

All four modes passed 600-frame quality. Full throughput gain of rowhalftfast against the same-session FP32 control: 10.61% GPU and 11.10% sync. Minimum selection gate was >3% gain in both timings. The other row methods were slower despite fidelity. Detailed data and rejected batch sizes in [stage23_vulkan_summary.json](stage23_vulkan_summary.json).

### Native ISA verified

Vulkan pipeline executable ISA on the Radeon 8060S contains `v_pk_fma_f16` for the paired conic twice, `v_exp_f16_e32` for both half lanes, `v_mul_f16_e32` for half weights, and `v_fma_f32` for FP32 operations. 42 VGPR, 30 SGPR, 8192 bytes actual LDS usage, no scratch. Driver executable metadata reports subgroupSize=128 (not used as a hardware wave-size claim); Vulkan pipeline explicit wave32 requirement is retained.
