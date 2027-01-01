# Stage21 — Vulkan large-splat scheduling, wave32/FMA and Zen5 SIMD

**2027-01-01, MS-S1 Max, AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), Vulkan SDK 1.4.370.0.** This is inference-only research using the exact original Flash4DGS Sear Steak CPS checkpoint, not an updated trainer or production player.

## Measured result

1352×1014, original author's CPS iteration 7000, same camera and normalized G/C/O identity. Timing: 300 frames, four passes, 1 s warmup per pass, first 11 discarded (4×289 timed samples), no image readback. GPU timestamps / HIP stream events and synchronized wall are reported separately. Moving is a small continuous translation+yaw from the original held-out camera with a shared C++ path and identical per-frame camera-array SHA on both backends; it is not a paper held-out moving-camera ground-truth sequence.

| Backend / path | GPU timestamp or stream FPS | Plain synchronized FPS | Event wall FPS |
|---|---:|---:|---:|
| Stage20 Vulkan, fixed |543.94|493.13|493.46|
| Fresh ROCm 10.4 HIP mode4, fixed |570.87|508.55|521.23|
| **Stage21 Vulkan, fixed** |**657.99**|**602.88**|**593.40**|
| Fresh ROCm 10.4 HIP mode4, moving |498.36|487.85|474.83|
| **Stage21 Vulkan, moving** |**661.66**|**596.43**|**598.85**|

Versus Stage20 fixed: +20.97% GPU timestamp and +22.25% plain sync. Versus fresh ROCm 10.4 fixed: +15.26% GPU/event interval and +18.55% plain sync. Moving: +32.77% GPU/event interval and +22.26% plain sync; HIP moving events include camera update/transfer and host stalls, not a pure GPU kernel sum. Vulkan updates a persistent uniform and submits a pre-recorded command buffer with indirect projection dispatch. Separate sequential backend timing sessions, not paired per-frame; compare the pass arrays in [stage21_vulkan_summary.json](stage21_vulkan_summary.json). Actually loaded app-local amdhip64_7.dll 10.0.3690.0 verified, HIP API 71926504, TheRock package 10.4.0a20261220. System32 7.17 DLL is not the benchmark runtime.

External reference: user-provided updated RTX 4090 Sear Steak 3704 FPS / 34.17 dB. Current fixed 657.99 GPU FPS is 17.76% of that FPS number. The quoted 29.7/82.6 TFLOPS peak-FP32 ratio is 35.96%, suggesting an illustrative, not guaranteed 3704×0.3596 ≈ 1332 FPS comparison target. Current measured GPU FPS is about 49.4% of that target. No claim of identical external timing protocol, hardware clock, memory traffic, matrix acceleration, vendor compiler or updated upstream implementation. Peak FP32 alone does not predict raster and sort throughput.

## Fidelity — all 600 frames compared in RAM

Original model SHA 99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077. Stage19 native reader checks hashes, shapes and CRCs. Same normalized buffers, camera identity, full resolution and FP32 compositing. Local named pipe streams every HIP RGB-float frame to the Vulkan quality checker in RAM; no duplicate raw render file.

| Quality | Fixed 300 | Moving 300 |
|---|---:|---:|
| HIP PSNR vs holdout |34.129862550839 dB| — |
| Vulkan PSNR vs holdout |34.129856232341 dB| — |
| Mean per-frame RGB-float RMSE vs HIP |9.916153e-6|1.186665e-5|
| Maximum frame RGB-float RMSE vs HIP |4.352234e-5|8.861076e-5|
| Maximum individual RGB-channel absolute difference |0.03417115|0.06311613|
| Buffer overflow |0|0|
| Maximum per-tile count, cap 2048 |645|649|
| Max separated large splats/frame |1187|1217|

Fixed PSNR change -0.00000632 dB; Stage20 sample FP32 RGB hashes (0,150,299) also match Stage21. Effectively unchanged image quality, not bit-identical across HIP and Vulkan; isolated channel maxima disclosed. No real moving GT means moving quality is equivalence to HIP, not novel-view PSNR. Reproduction checks frame count, camera identity, overflow, fixed PSNR within 0.01 dB, mean pixel RMSE ≤2e-5 and max frame RMSE ≤1e-4. These are regression tolerances for this known checkpoint and trajectory, not universal guarantees.

## Optimization and profiles

- Separate large splats (candidate rectangle exceeds 32 tiles) to an indirect dispatch with a 32-lane group per Gaussian, avoiding single-lane divergent long tile loops. Small ones stay in projection. Same ellipse and opacity cutoff; capacity guarded. SoA geometry, DC-only SH specialization, FP32 FMA. 32 shard counters per tile and stable depth+original slot sort; subgroup prefix/bitonic operations avoid many LDS barriers. Project/sort/large-dispatch explicitly require subgroup 32 via Vulkan 1.3 subgroupSizeControl and computeFullSubgroups. Blend uses original 16×8 baseline/default subgroup sizing since forcing wave32 was slower.
- Reusable plain, timestamp, and readback command buffers with persistent uniform+indirect parameters. No mid-frame CPU pair count readback.
- Zen5 AVX512/FMA temporal candidates: CPUID and XGETBV guard SSE2/AVX2/AVX512F/FMA and OS state. Scan 16 double candidates per loop via two 8-lane comparisons, masked 32-bit ID compression. Same Stage19 reference lists, offsets, lengths; no approximation or changed G/C/O. Production checks known candidate-list SHA, with scalar fallback.

| GPU stage fixed | Stage20 ms | Stage21 ms |
|---|---:|---:|
| projection/binning |0.73991|0.39805|
| sort |0.28139|0.30370|
| compose |0.81715|0.81803|
| Total |1.83845|1.51978|

Compose is 53.83% of measured GPU duration, projection 26.19%, sort 19.98%. The illustrative 1332 FPS target needs ≤0.751 ms/frame, shorter than compose alone; CPU-only improvements cannot reach it. Fixed GPU p95 1.54356ms. CPU/queue input update 0.000152ms, submit/reset 0.084670ms, blocking fence wait 1.600393ms, timestamp query read 0.007125ms (not in reported event-wall interval). Moving update 0.000514ms, submit 0.079413ms, wait 1.589944ms. Fence wait includes GPU/driver/OS completion, not CPU instruction time.

| CPU temporal setup | ms | full exact candidate lists |
|---|---:|---|
| Stage19 scalar, one run |939.86|yes|
| Precompute scalar, 3-run mean |453.07|yes|
| SSE2, 3-run mean |322.08|yes|
| AVX2, 3-run mean |225.63|yes|
| AVX512, 3-run mean |130.90|yes|
| AVX512+FMA bounds, 3-run mean |131.15|yes|

7.18× speedup for this one-time component, not whole-render. Normal production setup (reader/hash, pipelines, upload and index) ~0.81–0.86 s, SIMD candidate generation plus checksum ~193–196ms. Full CPU diagnostic profiling takes ~5.5s due to all variant comparisons. CPUID-selected default FMA bounds validated checksum; --profile-cpu selects measured fastest exact path. CPU object disassembly contains movmskpd (SSE2), vcmple_oqpd (YMM), vfnmadd231pd / vfmadd231pd (ZMM), vpcompressd. AMD driver pipeline actual ISA.cs includes v_fma_f32 in projection and blend. Project VGPR52/SGPR38/LDS0/scratch0; sort VGPR18/SGPR29/LDS16896/scratch0; compose VGPR24/SGPR36/LDS6144/scratch0. Driver executable property returned anomalous subgroupSize=128 despite device supported range32..64; not used as independent wave-size proof. Required wave32 setup and full quality gates were validated.

### Tested and rejected alternatives

- SoA/fast-DC alone, wave32 bitonic, sharding, FMA-only project, pre-recorded commands offered modest improvement; large-splat dispatch was material. Thresholds8/16/32/64 pilots ~656–659 GPU FPS; 32 selected. 8/16 shards on the split path slower (~621/646 GPU FPS).
- Forced wave32 compose ~598–599 FPS vs ~659 baseline blend on split path. Wave32 microtiles, 8×8/16×16 group cull, precompacted micro-list/exact ellipse subset slower (~454–512 FPS in respective pilots). Native FP16 color multiply (SPIR-V actually includes Float16, OpTypeFloat 16 and OpFMul %v3half) and packed RGB16 LDS slower (~471–479 FPS). Not adopted; timing-only / 3-point pilots are not full quality gates.
- Vulkan graphics raster path uses depth-ordered tile instances, RGBA32F fixed-function front-to-back blending and indirect draw. 3 sampled views after validation corrections work, but ~145 GPU FPS and cannot exactly implement early transmittance cutoff. Rejected.
- Device advertises cooperative matrix support, but no new cooperative-matrix kernel is claimed in Stage21. Stage19 real HIP WMMA was not beneficial for tiny geometry transforms, and approximations changed depth/RGB. Current bottleneck is spatial binning/sorting/compositing rather than dense GEMM.

## Reproduction

    ./build_stage21_vulkan.ps1
    ./build_stage21_hip104.ps1 -Python313 'C:/path/to/isolated/ROCm10.4/Python313'
    ./run_stage21_compare.ps1 -Data 'C:/private/official_flash4dgs/sear_steak'

Windows x64 MSVC C++17, official LunarG SDK 1.4.370.0, gfx1151 HIP 10.4. Use an isolated GPU window; scripts do not stop unrelated jobs. Named-pipe quality and independent synchronized timing. Default big32fma / wave32 project+sort / 32 shards / baseline blend. Explicit diagnostic flags and --no-wave-project for unforced project subgroup mode. --isa captures local driver internals, never used for benchmark timings. Final one-frame validation layer check and ISA capture succeeded, no Khronos validation errors. No data, weights, images/videos, SPIR-V, DLL/EXE, driver dumps or generated assets in git. Original Neural 3D Video dataset is CC BY-NC 4.0; noncommercial research with that dataset. See [Stage19](README_STAGE19_NATIVE_WMMA.md), [Stage20](README_STAGE20_VULKAN.md), [Flash4DGS](https://github.com/BinCVER/Flash4DGS), [author checkpoint](https://huggingface.co/laputazz/Flash4DGS).
