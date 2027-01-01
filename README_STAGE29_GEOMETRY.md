# Stage29 — split budget-aware geometry residency

2027-01-02 (JST), MS-S1 Max / Ryzen AI Max+ 395 / Radeon 8060S RDNA3.5
(gfx1151), Windows, Adrenalin 26.12.1 (32.0.32031.5009),
Vulkan SDK 1.4.370.0, HIP 10.4 reference.

**Accepted high-memory mode:**
`--project big32unrollcached --sort depth256wg --compose packedpipebranch32 --geometry-cache 4`.
The original Stage25 default remains available. Use this new opt-in when there
is sufficient safe UMA budget. Rendering remains interactive and camera-independent,
not a cached RGB/video or fixed-path replay.

## Why this works

Original projection indexed each time bin's candidate IDs, then gathered 18
geometry values from model-global SoA. Stage29 uses exact CPU packing to
duplicate the immutable geometry values into *bin-local slot-ordered SoA*, with
all 18 floats (including temporal mean, scale and opacity) unchanged. Thus
lanes in a wave read adjacent fields per column. SH still uses original
coefficient IDs. Every frame recomputes temporal terms, view-dependent SH,
camera projection, visibility, binning, exact depth/slot sorting and composition.
The cache depends on model and temporal-bin candidate list only, not on a
camera pose, a specific frame, background, or previously rendered image.
Arbitrary timestamps and arbitrary cameras can use a resident time bin.

Split 128 bins into independent blocks of four bins, 32 allocations total.
A separate descriptor set and three pre-recorded command buffers per block
bind just that block. The geometry offset is a checked exactly representable
float integer; fallback uses the untouched original projection pipeline.
No dynamic descriptor indexing, Python runtime or additional GPU frame-copy
is required. CPU packing is checked against the original indexed floats.

- Optional 1/2/4 bins per block; maximum 128 MiB per allocation independent
  of device limit; verified selected block peak 42,948,936 B.
- Check reported maintenance3 maxMemoryAllocationSize, maxStorageBufferRange,
  maxMemoryAllocationCount, descriptor storage limits, actual chosen
  host-visible coherent device-local heap, Windows physical/commit availability
  and Vulkan heap budget. Budget is also tracked cumulatively across blocks.
- No reported budget, failed memory allocation, or limit reached: stop allocating
  and use baseline pipeline for nonresident bins. Every 300 requests recheck
  pressure and evict all optional geometry storage if headroom is breached.
  Runtime eviction was not deliberately forced; constrained-residency fallback
  was exercised on real GPU, not by exhausting system memory.
- The new driver reports maxAllocation 2,147,483,648 B and maxStorageBufferRange
  4,294,967,295 B. The earlier experimental 3.59 GB monolithic design was above
  that reported allocation limit, a credible explanation for prior device loss
  but not proof of causality on the old driver. It is not present in source
  and was not retried.

## Real GPU staged memory limit tests

Same 30 fixed frames per test, all equal mean RGB PSNR 34.1373062787 dB,
sampled endpoint hashes equal to baseline, finite and zero tile overflow.

| Explicit limit | Resident bins | Extra allocated bytes | Hits/misses (30 frames) |
|---|---:|---:|---:|
| 16 MiB | 0 | 0 | 0 / 30 |
| 64 MiB | 4 | 41,571,072 | 1 / 29 |
| 256 MiB | 24 | 253,324,296 | 6 / 24 |
| 512 MiB | 48 | 500,287,680 | 11 / 19 |
| 1024 MiB | 104 | 1,071,523,152 | 24 / 6 |
| 2048 MiB | 128 | 1,316,740,536 | 30 / 0 |

For 128-bin residency in fixed timing run, OS available physical
104,946,028,544 B, available commit 114,028,023,808 B, Vulkan heap budget
70,531,891,200 B/heap usage 219,476,804 B before allocation. Safe incremental
allowance 52,473,014,272 B; optional geometry uses 1.3167 GB (~1.226 GiB), not
all available RAM. CPU packing measured 801.354 ms fixed and 830.748 ms moving,
separately from render throughput. Setup ~1.6 seconds total.

100-frame pilot, one pass: 1/2/4 bins per block respectively 943.653/944.847/
944.684 GPU FPS; 128/64/32 allocations; peak block 10.75/21.50/42.95 MB.
Four bins selected for nearly equal GPU speed with fewer allocations.

## Complete quality and five-pass speed gate

Original Sear Steak CPS checkpoint, SHA
99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077,
1352×1014, 300 fixed plus 300 continuously moving frames per mode, five passes
x289 measured frames, original HIP 10.4 all-float RGB reference.
Same declared gate as Stage25–28, full finite RGB checks, no overflow.
Fixed PSNR 34.1231458085317 dB vs HIP 34.129862550839, fixed mean RMSE
0.000235011034241723, max frame RMSE 0.000239572697, max RGB delta0.034193754.
Moving mean RMSE 0.0002350776656, max frame RMSE0.0002519833, max RGB
delta0.063060313. Matching aggregate metrics and sampled hashes to Stage25
(no claim of direct byte-for-byte comparison of all image pixels).
No moving GT. 300/300 bin-cache hits each quality trajectory; no misses
during warmups or measurement. CPU budget and packing test passed, SPIR-V
validation passed.

| Mode | Fixed GPU FPS | Fixed sync FPS | Moving GPU FPS | Moving sync FPS |
|---|---:|---:|---:|---:|
| Stage25 same build/session | 843.720 | 710.083 | 847.240 | 740.321 |
| Stage29 geometry4 | **945.014** | **826.363** | **948.051** | **829.095** |

Fixed GPU +12.006%, sync +16.376% vs immediately preceding baseline;
the baseline fixed wall passes showed variability (636–755 FPS).
Even against the earlier same-driver Stage25 baseline (846.531 GPU /
748.096 sync, measured in driver comparison), fixed +11.634% GPU / +10.462%
sync, moving +11.825% GPU / +11.336% sync. Thus the 3% quality/speed
adoption gate is satisfied conservatively.

Fixed breakdown: project **0.392150 → 0.265617 ms** (−32.27%),
sort 0.259379 → 0.259627 ms, compose 0.533698 → 0.532940 ms.
The main gain is reduced indexed projection memory traffic,
not changes to binning/sorting/compositor or quality thresholds.

Initial same-checkpoint HIP simple-port historical GPU span 352.209 FPS:
Stage29 fixed GPU **2.6831×**. The author-reported updated RTX4090
3,704 synchronized wall FPS is not a matched GPU timer; using the specified
FP32 peak ratio (29.7/82.6 TFLOPS) as an illustrative objective yields
~1,332 FPS, not a theoretical guaranteed bound. Stage29 GPU 945.014 is
~71.0% of that illustrative throughput. No claim of parity with RTX4090.

## Reproduce and limitations

Build with build_stage21_vulkan.ps1, then run_stage29_geo_pilot.ps1 and
run_stage29_geo_compare.ps1, supplying the same local original checkpoint.
Source, aggregate logs and scripts only; research footage/weights not included.
Full output stage29_geometry_summary.json.

The time-only caches 3/5 were not adopted. Combined time+geometry, device
selection beyond gfx1151 and independent trained models are not tested
by this experiment. Geometry-only Stage29 accepted as opt-in after exact
checkpoint quality conditions. Do not presume the same improvement for
other models, GPUs, or lower available memory.
