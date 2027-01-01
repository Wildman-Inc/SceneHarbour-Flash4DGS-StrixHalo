# Stage20: Flash4DGS Vulkan compute inference on Strix Halo

## Result (2027-01-01 JST)

All numbers below use the **original author's Sear Steak CPS iteration 7000**, same normalized G/C/O bytes and camera hash, cam00 at 1352×1014, 300 timestamps i/299 on the same MS-S1 Max (Ryzen AI Max+ 395, Radeon 8060S/gfx1151, Adrenalin 26.11.2). The baseline is a **fresh native C++ ROCm 10.4 nightly** build of Stage19, not the older 10.2 result. See [measured JSON](stage20_vulkan_summary.json) for complete timing passes and hashes.

| Renderer (full quality gate / four passes) | GPU FPS | Plain synchronized FPS | Event-wall FPS | RGB-float PSNR |
|---|---:|---:|---:|---:|
| ROCm 10.4/HIP, full radix mode 0 | 522.91 | 463.39 | 487.00 | 34.12986255 dB |
| ROCm 10.4/HIP, stable radix mode 4 | 533.51 | 490.05 | 498.18 | 34.12986255 dB |
| Vulkan initial (single append counter per tile) | 260.27 | 244.95 | 245.17 | 34.12985621 dB |
| Vulkan initial + fixed-camera angular cache | 270.53 | 257.63 | 249.44 | 34.12985623 dB |
| **Vulkan 8-shard, dynamic SH** | **543.94** | **493.13** | **493.46** | **34.12985621 dB** |

Vulkan 8-shard versus HIP stable mode 4: +1.95% GPU timestamp FPS, +0.63% plain synchronized FPS, -0.95% event-wall FPS. Different sessions, not alternating or paired; HIP plain per-pass 455–513 FPS and Vulkan 491–498 FPS demonstrate ordinary variability. These measurements establish essentially equal end-to-end throughput and equal PSNR at reported precision, **not a statistically established Vulkan win**. GPU timestamp and HIP event intervals include their own dispatch/synchronization characteristics and are not inferred from paper RTX 4090 FPS. The original author paper's [arXiv v1](https://arxiv.org/html/2612.30011v1), Table 12, reports RTX 4090 Sear Steak 1,930 FPS at 34.17 dB. The revised [arXiv v2](https://arxiv.org/html/2612.30011v2), Table 12, reports 3,704 FPS at the same PSNR (3,387 FPS is the six-scene mean). Both are external, different-device results, not independently recreated or matched timing tests. The MS-S1 Max's nominal 256 GB/s shared-memory bandwidth versus the RTX 4090's 1,008 GB/s (25.4% of peak bandwidth) is hardware context, not a throughput prediction. The measured 493.13 synchronized FPS is 25.6% of v1 and 13.3% of v2; these ratios are illustrative only because the timing implementations differ.

Quality: all 300 held-out images, original CPS/checkpoint hash 99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077, identical normalized G/C/O and fixed camera. Mean RGB8 PSNR HIP 34.11520027 dB vs Vulkan 34.11519241 dB. The 6.34e-6 dB floating-point PSNR difference is tiny, but shader/compiler FP arithmetic differs: **Vulkan is not claimed bit-identical to HIP**. Initial dynamic Vulkan and 8-shard dynamic Vulkan have identical sampled FP32 RGB hashes at frames 0, 150, 299 and exactly the same mean PSNR. No capacity overflow across all 300 quality frames and all timing passes; maximum tile occupancy 645 of 2048 in optimized mode. Any shard overflow is an explicit run failure, never silent truncation. Full cross-backend per-pixel error and arbitrary moving-camera trajectories were not measured.

## Implementation

The Vulkan pipeline runs projection, spatial binning, sorting, and alpha composition entirely with compute dispatches. There are no CPU per-frame Gaussian projections, Python/Torch runtime, HIP kernels, intermixed backend operations, or host-count synchronization before composition. The host prepares the same 128 temporal candidate bins as Stage19 once, then sets frame and camera parameters. GLSL follows the existing independent implementation's temporal conditional Gaussian, SH bands, covariance Jacobian, compact ellipse bounds, intersection/cutoff/early termination and FP32 compositing. Depth sort key is the positive float depth bits with point slot as tie-breaker (no reliance on atomic append order).

- Initial code uses a single atomic tile counter, an append list and workgroup-local bitonic sort. It requires no global device radix and avoids global CPU synchronization, but the hot tile atomics serialize heavily.
- Four/eight sharded counters partition writes by point-slot modulo shard count; each shard reserves a bounded slice. The sort dispatch gathers shard lists into workgroup memory, sorts by depth and slot, and writes the merged tile list. The compose dispatch uses the merged length.
- The optimized tile capacity is 2048 entries, with 256 entries per shard for 8-shard mode; workgroup sort shared memory decreases 32 KB → 16 KB. Data/list allocations persist across frames.
- GPU timestamps for initial → 8-shard dynamic: projection+binning 2.487 → 0.740 ms, tile sort 0.517 → 0.281 ms, compose 0.839 → 0.817 ms; full GPU duration 3.842 → 1.838 ms (2.09× faster).
- Optional fixed-camera angular cache evaluates spatial SH bases only once in CPU FP32, leaves temporal harmonics on GPU. It is valid only for the fixed camera; camera translation requires cache regeneration. Single-shard cached full quality was tested. Eight-shard cached was a **timing-only 1-pass pilot** (553.18 GPU FPS / 499.64 plain FPS); not promoted as the validated default or as moving-camera performance.

Vulkan implementation is model/inference research for the original paper data, not a trainer, production player, or generic arbitrary-asset loader. Its bounded per-tile list is intentionally explicit. Scenes with dense overlap can exceed that bound and need a larger/sharded paging strategy, not dropping points. Fallback to the already independently validated HIP path remains appropriate.

## Reproduce

Hardware Vulkan API 1.4.359, Windows loader and driver supplied by AMD. Build uses Vulkan 1.2 SPIR-V features; final optimized shaders tested with LunarG Vulkan SDK 1.4.370.0, compiled host with 1.4.341.1 headers. All twelve generated SPIR-V modules pass spirv-val on 1.4.370.0. No SDK/runtime system change by this benchmark. The driver/SDK installation status is managed separately.

PowerShell, Windows x64, Visual Studio 2022, CMake, LunarG SDK:

    ./build_stage20_vulkan.ps1
    $data = 'C:/private-research/official_flash4dgs/sear_steak'
    ./outputs/stage20_vkbuild/Release/stage20_vulkan.exe $data outputs/stage20_shaders outputs/stage20_vkbuild/optimized.json --passes 4 --shards 8
    # baseline / optional alternatives
    ./outputs/stage20_vkbuild/Release/stage20_vulkan.exe $data outputs/stage20_shaders outputs/stage20_vkbuild/single.json --passes 4 --shards 1
    ./outputs/stage20_vkbuild/Release/stage20_vulkan.exe $data outputs/stage20_shaders outputs/stage20_vkbuild/cache_pilot.json --passes 1 --shards 8 --cached --timing-only
    # Fresh ROCm baseline. A specific 10.4 environment is mandatory.
    ./build_run_stage20_hip104.ps1 -Data $data -Python313 'C:/path/to/ROCm10.4/Python313'

Run data directory requires the author's original cps_export.npz, cameras.json and held-out cam00_rgb_1352x1014.npy. Reuses Stage19 checked native reader (SHA256, CRC, array bounds, dtype/shape validation). The held-out Neural 3D Video data is CC BY-NC 4.0; original checkpoints have separate rights. **No data, weights, images, videos, generated SPIR-V, DLLs or executables added to git.** Only code and aggregate metrics. See README_STAGE19_NATIVE_WMMA.md for provenance.

Exactly matching protocol: warm up one second for each pass; 300 timestamps i/299, discard first 11, four passes of 289 timed frames each for full runs. Plain sync covers CPU frame submission + device completion and does not include data loading, one-time camera/model setup, display or image readback. GPU timestamps divide projection, sort, compose; event-wall sync is measured independently. Quality uses a GPU transfer to host-cached memory, outside timing. Timing-only pilots are not quality measurements. ROCm 10.4 package 10.4.0a20261220, compiler HIP 7.19.26504-12678c7cba, runtime file version 10.0.3690.0. Windows loader otherwise selects System32 AMD runtime (7.17), so isolated application-directory hardlinks to verified ROCm DLLs are used; actual loaded DLL path was checked. No ROCm/driver global modifications.

Source: independent renderer derived from earlier SceneHarbour code. [Flash4DGS paper/repository](https://github.com/BinCVER/Flash4DGS) and [author's checkpoint](https://huggingface.co/laputazz/Flash4DGS) are reference and benchmarking assets only, not included here.
