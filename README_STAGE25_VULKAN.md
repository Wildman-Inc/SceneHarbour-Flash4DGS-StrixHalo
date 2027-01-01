# Stage25 — projection SH specialization and exact tile-sort scheduling

2027-01-01, MS-S1 Max Ryzen AI Max+ 395 / Radeon 8060S gfx1151, Vulkan SDK 1.4.370.0. Original official Sear Steak CPS SHA-256 99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077, 1352×1014.

Selected fast mode: **--project big32unrollcached --sort depth256wg --compose packedpipebranch32**. Existing strict FP32 base and prior validated fast routes remain selectable.

## Design and rationale

- Specialize SH evaluation to the six official level counts (1/4/9/16/32/48); constant-index unrolled FMAs keep the original ordered accumulation. 67.8% of the 450,886 points are DC-only. Avoid rearranging model slots; the stable depth/slot tie-order is preserved. SH grouping via a separate permutation was tested and rejected due degraded memory locality.
- Cache exact FP32 projected depth in a compact separate array and retain original P for geometry and big-splat dispatch. Sort no longer reads strided P.z. 1.8 MB of actual depth values; the optional generalized factor+depth allocation is 9.02 MB, only the depth region is touched in the chosen path. No new data disk copy.
- Tile sorter uses 256 workgroup invocations with explicit required wave32, same stable bitonic comparator and shard count. Results in smaller phase times than 32/64/128/512 thread alternatives. The sorted depth/slot keys and original capacity are maintained. Stage24 4-splat FP16 transmittance with FP32 RGB compositor unchanged.
- Actual driver ISA reports projection 95 VGPR (vs 52 for former projection), 40 SGPR, no scratch, no LDS; sort 18 VGPR/30 SGPR, LDS16896 bytes, no scratch. Unroll increases register pressure; exact individual pipeline occupancy is driver-dependent, not inferred solely from register counts. Driver executable subgroupSize metadata reflects 128/256 despite explicit wave32 pipeline and is not presented as physical wave size.

## 600-frame quality and 4-pass timing

Same original model, 300 fixed and 300 continuously moving frames; local HIP named-pipe all-float RGB comparison; 4 passes x289 measured frames (11 discarded per pass), separate plain synchronized wall and GPU timestamps. Quality gates remain unchanged: all finite, zero overflow, matching path/checkpoint/600-frame evidence, fixed abs PSNR delta <=0.01 dB, mean frame RMSE <=0.0015, max frame <=0.003, max RGB delta <=0.1. Adoption also requires >3% improvement in fixed GPU and synchronized wall throughput.

| Mode | Fixed GPU | Fixed sync | Moving GPU | Moving sync | Fixed PSNR | Quality | Adopted |
|---|---:|---:|---:|---:|---:|---|---|
| packedpipebranch32-big32unrollcached-depth256wg | 845.58 | 762.58 | 848.19 | 761.26 | 34.12315 | PASS | YES |
| packedpipebranch32-big32unroll-wave256wg | 840.10 | 752.40 | 843.08 | 758.75 | 34.12315 | PASS | no |
| packedpipebranch32-big32fma-wave | 813.37 | 737.07 | 815.80 | 730.95 | 34.12315 | PASS | no |

Chosen model reached 2.401x the historical initial official-CPS HIP GPU-span baseline (352.209 FPS, Stage22 caveat). Fixed GPU +3.96%, wall +3.46% vs remeasured Stage24. Moving GPU +3.97%, moving sync +4.15%. Fixed PSNR 34.12314581 vs HIP 34.12986255 dB, fixed mean RMSE 0.000235011, max frame 0.000239573, max RGB 0.034193754; moving 0.000235078 / 0.000251983 / 0.063060313. Same aggregate metrics and sampled hashes as Stage24, not a direct bitwise comparison of all Vulkan images. Cacheless variant passed quality but only +2.08% synchronized improvement and is not chosen.

Fixed GPU breakdown: project 0.392181 ms, sort 0.258849 ms, compose 0.531594 ms. Total 1.182623 ms; project+sort 55.0% of GPU interval. Relative to updated external RTX4090 3704 FPS, plain synchronized 762.58/3704=20.6%; GPU timestamp ratio is reported separately. Illustrative peak-FP32 ratio goal 3704×29.7/82.6≈1332 FPS; current GPU FPS 63.5% of this goal. Peak FLOPS alone is not predictive of sort, atomics, memory locality and wave execution.

## Diagnostic pilots (100 frames, one pass; not adoption evidence)

| Candidate | GPU FPS | Sync FPS | Projection ms | Sort ms | Compose ms |
|---|---:|---:|---:|---:|---:|
| wg256depth | 846.37 | 765.77 | 0.392 | 0.258 | 0.531 |
| wg256 | 843.84 | 760.45 | 0.384 | 0.277 | 0.524 |
| proj256sort256 | 841.44 | 748.48 | 0.388 | 0.277 | 0.523 |
| proj64sort256 | 839.01 | 771.24 | 0.386 | 0.277 | 0.529 |
| unrolldepth | 827.75 | 737.08 | 0.392 | 0.285 | 0.532 |
| unroll | 822.57 | 749.18 | 0.385 | 0.303 | 0.528 |
| unrollpredc | 818.93 | 751.50 | 0.389 | 0.303 | 0.529 |
| predcdepth | 817.37 | 736.01 | 0.413 | 0.284 | 0.526 |
| depth | 816.46 | 740.62 | 0.408 | 0.285 | 0.532 |
| scatterboth | 814.74 | 755.04 | 0.417 | 0.281 | 0.530 |
| base | 812.62 | 729.45 | 0.399 | 0.303 | 0.529 |
| scatter | 809.78 | 730.08 | 0.399 | 0.307 | 0.528 |
| factor | 806.73 | 736.53 | 0.407 | 0.306 | 0.527 |
| both | 803.83 | 731.94 | 0.427 | 0.287 | 0.530 |
| predc | 797.88 | 680.14 | 0.428 | 0.308 | 0.518 |
| wg512 | 774.13 | 689.25 | 0.383 | 0.380 | 0.528 |
| wg64depth | 767.49 | 708.61 | 0.392 | 0.380 | 0.531 |
| wg64 | 762.32 | 699.57 | 0.383 | 0.400 | 0.528 |
| groupscatterdepth | 679.60 | 606.40 | 0.660 | 0.278 | 0.533 |
| groupdepth | 677.17 | 626.55 | 0.660 | 0.284 | 0.533 |
| group | 675.74 | 612.28 | 0.642 | 0.309 | 0.529 |
| groupscatter | 668.47 | 614.84 | 0.652 | 0.315 | 0.529 |
| wg32 | 642.18 | 579.43 | 0.381 | 0.648 | 0.528 |
| unrollmerge | 584.11 | 517.07 | 0.380 | 0.804 | 0.528 |
| merge | 578.80 | 524.21 | 0.396 | 0.804 | 0.528 |

Factor precompute cache increases projection traffic without a material compose gain. Scatter flattening adds barrier and memory traffic; binary-rank merge has much heavier shared storage and random searches, sort ~0.8ms vs ~0.3ms. Grouped SH dispatch worsened projection from ~0.4ms to ~0.65ms despite more uniform levels. Avoid these locally measured regressions in default pipeline.

For further meaningful acceleration, Stage25 indicates the need for structural changes rather than another threshold micro-tune: cooperative global pair reservation and compact ellipse traversal in the author rasterizer; evaluate a global radix-sort backend or compact adaptive tiles, with exact depth-tie and same coverage checks before adoption. A camera-fixed-only SH color cache could speed the fixed view but must not be conflated with moving performance. No claim of full theoretical saturation.

## Reproduce

Run build_stage21_vulkan.ps1 -SdkPath C:/VulkanSDK/1.4.370.0 then run_stage25_compare.ps1 -Data <local original official checkpoint and camera/GT directory>. [stage25_vulkan_summary.json](stage25_vulkan_summary.json) includes metrics, gate, diagnostic pilots and ISA statistics. No distributed checkpoint, dataset, duplicate render video or compiled binary.
