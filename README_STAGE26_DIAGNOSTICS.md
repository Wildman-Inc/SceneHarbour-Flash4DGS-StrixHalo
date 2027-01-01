# Stage26 — structural experiments, convergence and final regression

MS-S1 Max Ryzen AI Max+ 395 / Radeon 8060S gfx1151, Vulkan SDK 1.4.370.0. Original Sear Steak official CPS SHA-256 99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077, 1352x1014.

**No new candidate adopted.** Stage25 selected setting remains **--project big32unrollcached --sort depth256wg --compose packedpipebranch32 --shards 32**. Strict FP32 default remains available. All variants below are experiments; no production switch or changed equivalence thresholds.

## Final fresh-compile regression

Compiled and SPIR-V validated the four selected shaders from current sources. Compared all RGB float pixels against ROCm10.4 HIP reference for 300 fixed and 300 moving frames, exact model/camera identity and zero overflow; no non-finite pixels. Existing quality gate passed unchanged.

| Metric | Fixed | Moving |
|---|---:|---:|
| GPU FPS (four passes x289) | 846.458 | 846.738 |
| Plain synchronized FPS | 759.474 | 758.383 |
| Event wall FPS | 762.398 | 760.468 |
| Ground-truth PSNR | 34.12314581 dB | no GT |
| Mean-frame RMSE vs HIP | 0.000235011 | 0.000235078 |
| Maximum frame RMSE | 0.000239573 | 0.000251983 |
| Maximum RGB delta | 0.034193754 | 0.063060313 |

Within run-to-run variability of Stage25 published 845.58/848.19 GPU FPS. Retain Stage25 as published improvement point; this is regression verification, not another speedup stage. Initial historical official-CPS HIP GPU-span 352.209 FPS (Stage22 caveat), Stage25 2.401x. Fixed GPU breakdown 0.3940 ms projection / 0.2585 sort / 0.5289 compose.

## Negative experiments

Each uses 100 evenly sampled fixed-camera frames, one timing pass. Full image equivalence is not claimed for rejected pilots. No candidate justified a new full quality/timing gate after material throughput screening.

| Candidate | GPU FPS | Sync FPS | Projection ms | Sort ms | Compose ms |
|---|---:|---:|---:|---:|---:|
| pilot_shards32 | 853.86 | 750.45 | 0.393 | 0.258 | 0.521 |
| group_2_32 | 844.83 | 775.10 | 0.393 | 0.258 | 0.532 |
| nearest_32 | 844.46 | 754.20 | 0.394 | 0.259 | 0.532 |
| group_4_32 | 843.30 | 765.97 | 0.395 | 0.259 | 0.532 |
| local_packedlocaly | 834.77 | 756.85 | 0.395 | 0.259 | 0.544 |
| local_packedlocalellipse | 827.62 | 737.93 | 0.395 | 0.259 | 0.555 |
| pilot_shards16 | 823.40 | 751.22 | 0.433 | 0.250 | 0.531 |
| nearest_16 | 821.58 | 747.11 | 0.436 | 0.250 | 0.531 |
| group_4_16 | 821.42 | 737.93 | 0.436 | 0.250 | 0.531 |
| group_2_16 | 821.28 | 751.49 | 0.435 | 0.250 | 0.532 |
| half_halflisty | 781.47 | 707.95 | 0.393 | 0.383 | 0.504 |
| group_4_8 | 781.20 | 714.04 | 0.508 | 0.241 | 0.531 |
| group_2_8 | 779.34 | 715.98 | 0.511 | 0.242 | 0.531 |
| pilot_shards8 | 777.21 | 681.62 | 0.513 | 0.242 | 0.532 |
| group_4_1 | 766.79 | 701.94 | 0.587 | 0.190 | 0.527 |
| direct_packeddirectrows32 | 765.99 | 693.79 | 0.397 | 0.259 | 0.649 |
| group_2_1 | 765.68 | 703.97 | 0.588 | 0.190 | 0.527 |
| pilot_shards1 | 764.94 | 703.56 | 0.589 | 0.190 | 0.528 |
| nearest_1 | 764.47 | 700.58 | 0.590 | 0.190 | 0.527 |
| half_halflistellipse | 756.07 | 679.13 | 0.393 | 0.430 | 0.499 |
| direct_packeddirectrows64 | 728.27 | 666.64 | 0.398 | 0.260 | 0.716 |
| group_4_4 | 708.57 | 641.24 | 0.647 | 0.233 | 0.531 |
| pilot_shards4 | 707.69 | 633.96 | 0.651 | 0.234 | 0.528 |
| group_2_4 | 704.76 | 655.98 | 0.653 | 0.234 | 0.532 |
| pilot_shards2 | 641.70 | 581.26 | 0.803 | 0.225 | 0.530 |

- **Compact contiguous tile list (1,2,4,8,16 shards):** 1 shard reduces tile sort to ~0.19 ms but projection atomics contend (~0.59 ms vs ~0.39). 32-way sharding remains beneficial overall. Cooperative first-key reservation via subgroup ballot, thresholds 2/4 and 1/4/8/16/32 shards did not rescue it; sparse spatial coherence and unique shard keys leave little to aggregate.
- **Exact nearest-face ellipse intersection:** for positive-definite q(x,y), minimizing point outside the rectangle origin must be on at least one face closest to origin; both coordinates on far faces would allow motion toward origin decreasing q. Checking two nearest eligible edges is equivalent to four-edge enumeration; numerical degeneracy retains four edges. Independent seeded 1,000,000 random positive-definite double-precision test max difference 0, zero mismatches >1e-10; see test_stage26_nearest_face.py. GPU branching/ALU and occupancy did not materially reduce projection time.
- **16x8 per-half sorted lists:** y-only and conservative ellipse culling reduce compose ~0.03 ms but add 0.12-0.17 ms sort compaction; allocation ~89 MB, not adopted. In-workgroup wave ballot local compaction avoids allocation but adds work and loses performance. No all-pixel equivalence claim for rejected variants.
- **Direct cached row precompute:** removing one shared barrier by generating rows from global cache increases scattered reads, causing compose ~0.65-0.72 ms. Retain Stage24 shared row factor scheme.

## Convergence and next large structural experiment

Published Stage21/23/24/25 fixed GPU 657.99 -> 727.88 -> 811.07 -> 845.58; increasingly small gains and no Stage26 adoption. Illustrative peak FP32 29.7/82.6 TFLOPS ratio times updated external RTX4090 3704 FPS suggests ~1332 FPS, not a prediction. Current GPU timestamp throughput ~63.5% of illustrative goal; synchronized wall ~762.6/3704=20.6% of author synchronized wall. Reaching 1332 FPS needs ~0.751 ms total GPU interval vs current ~1.183 ms, a ~37% latency reduction. Even entirely eliminating sort (~0.259 ms) leaves ~0.924 ms, so composition and projection must also change.

**Recommended next project: compact global pair stream plus hierarchical radix/tile scheduling, independently benchmarked.**
1. Preserve normalized CPS, exact temporal active lists, tile coverage and tie order. Project geometry and pair counts once. Per-workgroup prefix scans and hierarchical global pair reservation target one atomic per block rather than per splat/tile, isolate large splats. Compact contiguous pairs as 64-bit tile/depth/slot key: 13 tile bits for 5440 tiles, full positive FP32 depth bits, 19 slot bits for 450886 points. Assert invariants; never truncate key.
2. Compare actual pair histograms and total bytes; build standalone Vulkan radix benchmark (4/8-bit passes, subgroup histograms, block prefix, coalesced scatter). Global full-key radix not automatically faster: ~500k pairs x8-byte key read/write x8 passes is ~64 MB/frame, ~0.234 ms at ideal 273 GB/s before histogram or synchronization, near current local sort. Evaluate hierarchical tile partition + depth-only sort or hybrid small local sort/large radix.
3. Keep exact-depth renderer fallback; compare per-tile key order incl adversarial ties and overflow. Investigate compact variable tiles after independently validating coverage (existing compact ellipse bin limit not invariant to tile geometry). Adaptive tile/batch scheduling rather than approximate full-frame cull.
4. Revisit author-style pipelined blend with subgroup work distribution and deep bins, profiling actual DRAM/L2 bytes, ALU utilization, LDS stalls, VGPR occupancy and wave issue before proceeding. Async multi-frame pipeline may improve production throughput but is not comparable to single-frame synchronous timing; report latency/throughput separately.
5. Require same 300 fixed + 300 moving RGB comparisons against HIP, no overflow, unchanged two-sided PSNR delta <=0.01 dB/mean RMSE <=0.0015/max-frame <=0.003/max-component <=0.1, four passes x289 samples, >3% both GPU and synchronized improvement. No noncommercial checkpoint, images, generated binaries, or duplicate renders in repository.

Author design reference: [Flash4DGS revision 2e8404a Apache-2.0](https://github.com/BinCVER/Flash4DGS/tree/2e8404a71f305029bb67240d541107ef3fcdf8d4), hierarchical pair reservation and global key sort. Stage26 independently expressed diagnostic implementation.

## Reproduce

build_stage21_vulkan.ps1 -SdkPath C:/VulkanSDK/1.4.370.0; run_stage26_regression.ps1 -Data <local official checkpoint/camera/GT directory>. Recreate each pilot from JSON project, sort, compose, shards with --frames 100 --passes 1 --timing-only. See [stage26_vulkan_summary.json](stage26_vulkan_summary.json) for all measured pilots and regression evidence, test_stage26_nearest_face.py for the mathematical diagnostic.
