# Stage24 — LDS compact row-pairs, four-splat pipeline, branchless transmittance

2027-01-01, MS-S1 Max Ryzen AI Max+ 395 / Radeon 8060S gfx1151, Vulkan SDK 1.4.370.0. Original official Sear Steak CPS SHA-256 99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077, 1352×1014.

Selected optional fast mode: **--compose packedpipebranch32 --project big32fma**. The existing strict FP32 default and Stage23 fast path remain available. Same geometry, depth ordering, original checkpoint, camera lists and 32 shards. Quality comparison against ROCm10.4 HIP reference over all 300 fixed and 300 moving views, four timing passes x289 measured, first 11 omitted per pass, no readback, GPU and synchronized wall separated.

## Changes

- Compact shared center/factor and FP32 color arrays rather than full projected structures; packed row peak/offset/slope as separate arrays, padded row stride avoids systematic shared memory bank alignment.
- Two native half2 pairs evaluated before four sequential front-to-back compositing steps (software pipeline). Native half transmittance/weight, FP32 color FMA. Branchless weight/stop updates preserve the rounded Stage23 fast result while reducing thread divergence.
- Workgroup batch 32 chosen after testing 32/48/64/96/128, padding, native pair/4-splat pipeline, branchless, half RGB and subgroup all-alpha cutoff. Actual driver ISA verifies four packed `v_pk_fma_f16` instructions in the 4-splat loop, native half exponent and FP32 FMA. LDS usage 3072 B vs Stage23 8192 B (-62.5%), VGPR 48 vs 42, SGPR 32, scratch 0. Driver executable subgroupSize=128 is not claimed as hardware wave size; the explicit wave32 pipeline remains.
- Original author algorithm reference: [Apache-2.0 CUDA implementation 2e8404a](https://github.com/BinCVER/Flash4DGS/tree/2e8404a71f305029bb67240d541107ef3fcdf8d4). Our GLSL is independently expressed. The original author uses four-splat evaluation and packed FP16 colors; the latter was deliberately not adopted under the strict comparison.
- Projection reciprocal reuse and fused ellipse q computation gave <=0.33% GPU increase in preliminary runs and were not adopted. Stage22 prior small-list and fusion experiments did not help; sort stays unchanged.

## Same-session 4-pass results

| Mode | Fixed GPU FPS | Fixed sync FPS | Moving GPU FPS | Moving sync FPS | PSNR fixed | Quality gate |
|---|---:|---:|---:|---:|---:|---|
| rowhalftfast | 731.25 | 666.76 | 734.67 | 667.93 | 34.12315 | PASS |
| packedall | 799.56 | 724.84 | 804.34 | 711.59 | 34.15557 | FAIL (two-sided PSNR) |
| packedall32 | 810.20 | 732.95 | 812.27 | 735.21 | 34.15557 | FAIL (two-sided PSNR) |
| packedpipebranch32 | 811.07 | 728.75 | 814.38 | 732.68 | 34.12315 | PASS |
| packedprecisef32 | 807.61 | 724.22 | 812.96 | 730.82 | 34.12326 | PASS |

Selected GPU gain 10.92% vs same-session Stage23, synchronized gain 9.30%. Initial historical same-checkpoint HIP GPU-span 352.209 FPS (see Stage22 baseline caveat): 2.303x. Previous fixed ROCm10.4 benchmark 570.867 GPU / 508.552 sync FPS, Stage21 reference. RTX 4090 original paper 1930 FPS, newer author/user reference 3704 FPS; CUDA synchronized wall cannot be equated to GPU timestamp. At theoretical FP32 29.7/82.6 TFLOPS ratio the illustrative target is 1332 FPS, selected mode reaches 60.9% of that GPU target, not a guaranteed limit. This is inference only.

Fixed GPU stage timings: projection 0.401266 ms, sort 0.303834 ms, compose 0.527832 ms vs Stage23 0.66866 ms. Remaining projection+sort account for 57.2% GPU interval. Further optimization likely requires global projection/bin reservation and tile sort scheduling, not just more blend loop tuning.

## Quality gate

Unchanged: fixed abs PSNR difference from HIP <=0.01 dB, mean RGB RMSE <=0.0015, max frame RMSE <=0.003, max component <=0.1, all finite, identical camera identity, zero capacity overflow. For selected path fixed PSNR 34.12314581 dB vs HIP 34.12986255 (delta -0.00671674 dB), RMSE 0.000235011, max frame 0.000239573, max RGB 0.034193754; moving RMSE 0.000235078, max frame 0.000251983, max RGB 0.063060313. No moving-view GT. These match Stage23 aggregate metrics and sampled RGB hashes; no claim of an independent full bitwise cross-comparison between Vulkan modes.

Packed FP16 colors yielded 34.15557161 dB, +0.02570906 dB vs HIP, not a quality loss but outside our **pre-existing two-sided equivalence gate**. Other metrics passed all 600 frames (fixed mean RMSE .000276350, max frame .000279924, max RGB .034276; moving .000278470/.000298591/.063169; zero overflow). It remains experimental rather than retroactively changing the gate. The isolated 20-frame quality test showed F32 color pipeline and branchless variant had identical sampled frame0 SHA to Stage23; switching just color to FP16 reproduced the systematic PSNR shift. Preserve F32 color. The precise T variant also passed but was slower than selected.

## Reproduce

Use build_stage21_vulkan.ps1 -SdkPath C:/VulkanSDK/1.4.370.0 and run_stage24_compare.ps1 -Data <local official checkpoint/camera/GT directory>. See [stage24_vulkan_summary.json](stage24_vulkan_summary.json) for every pilot, full gate, measurements, and selected ISA samples. Do not include non-commercial dataset/checkpoints, render images, generated binaries or raw duplicate videos in the public repository.
