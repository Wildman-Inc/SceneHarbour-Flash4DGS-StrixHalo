# Stage30 — fused compact tile output and bounded packed-key repair

Experimental renderer only. Based on accepted Stage29 (commit fdb93cd2), not a
change to the independent training path or default renderer.

## Source and design audit

- [Flash4DGS upstream HEAD 2e8404a7](https://github.com/BinCVER/Flash4DGS/tree/2e8404a71f305029bb67240d541107ef3fcdf8d4),
  Apache-2.0 LICENSE. HEAD README requires NVIDIA RTX 30+ CUDA 12.3–12.9,
  Linux/WSL2. No HIP/Vulkan backend is documented or established there.
- [InstantGS official ecabd19 Vulkan binning](https://github.com/jonggul2/InstantGS/blob/ecabd19b5277d0789ff6aa31d2fb0490839ab139/instantgs/vulkan/rasterizer/binning.slang)
  (L208–266: compressed depth/local slot, repair; L281 onward: long tile path)
  and [forward](https://github.com/jonggul2/InstantGS/blob/ecabd19b5277d0789ff6aa31d2fb0490839ab139/instantgs/vulkan/rasterizer/forward.slang)
  (L466–502: all-done check and grouped shared packet). These motivated
  independently expressed GLSL; no upstream source copied.

Stage29 official Sear Steak 1352×1014 fixed 945.014492 GPU and 826.362768
synchronized FPS; moving 948.051203 and 829.094575. PSNR 34.12314581 dB.
Historic initial HIP same-official-CPS GPU span 352.209 FPS (Stage22 caveat).
Stage27 compact path reduced sort alone to ~0.122 ms but its unsorted global
scatter cost ~0.157 ms. Stage30 removes that scatter and directly emits
the sorted compact stream.

### Candidates

- **compactfused:** prefix plan and scan remain; each tile loads directly
  from its original 32 shard lists, sorts full unsigned FP32 depth/slot in
  LDS using Wave32, outputs exact pairs into the precomputed compact range.
- **compactfuseddepth:** same, depth-only compare then exact ID tie repair.
- **compactfusedshard:** shard-striped gather directly into LDS before
  sorting, not an unsorted global pair write.
- **compactfusedkey:** compact ordinal width matches power-of-two padded
  tile length (at most 11 bits). Sort unsigned 32-bit (top depth bits |
  original local ordinal). Read preserved complete depth+slot and
  rank within each same-coarse-depth run, including exact duplicate
  tuples. Runs longer than 16 cause uniform exact full-key bitonic fallback.
  The output is the original full key, never a quantized depth order.
- **done / compactdone:** after each 32-splat packet, all four Wave32
  report whether any inside pixel retains nonzero transmittance; reuse
  the existing workgroup barrier, terminate only if all are closed.
  No alpha, transmittance, FP32 RGB or processing-order change.

Keep Stage29 geometry residency with private buffer ID and separate pipeline
slots, retaining descriptor limits, small bounded allocations and fallback.
The original sharded list is read-only during compact sorting and remains
available for quality verification. The big-splat list buffer is reused after
its indirect expansion completes; capacity explicitly covers both purposes.
Do not repeat the unsafe prior multi-GB single allocation.

## Verification

CPU-only independently expressed packed repair oracle: 1,404 cases, 550,476
pairs, 743 long-tie fallbacks, all exact. Sizes 0/1/2/15/16/17/31/32/33 through
2048; random positive float depth bits, exact and coarse ties, duplicate
keys. CPU group termination oracle: 30 cases, equal final FP32 color arrays.
These are algorithm checks, not executed shaders. All six new SPIR-V variants
compile and spirv-val Vulkan1.3; native C++ MSVC Release build and CTest pass.
No GPU run yet and no performance claim.

After explicit exclusive GPU authorization: build via existing
build_stage21_vulkan.ps1; set SCENEHARBOUR_GPU_EXCLUSIVE=YES, run
run_stage30_compare.ps1 -Data <local official checkpoint folder> -Hip
<existing local ROCm10.4 stage21_hip_compare.exe> -Phase pilot.
Smoke checks verify exact membership/count/full-depth/ID of every pair,
including original shards, before timing. Pilot quality 10 fixed frames and
100-frame timing, 1 pass; only serious improvements proceed to full gate.
Full=300 fixed+300 moving, identical HIP 10.4 RGB references, identities and
quality thresholds preserved (fixed absolute PSNR delta<=0.01 dB,
mean RMSE<=0.0015, max frame<=0.003, max component<=0.1, finite and zero
overflow), 5x289 measured timings; stage times plus synchronized wall
reported separately, same-session Stage29 comparison. Compare Sear Steak
and Coffee Martini independently. No noncommercial checkpoints/data, raw
renders, private training code or compiled binaries in the public repo.

## Hardware results (Radeon 26.12.1, 64GB dedicated UMA)

Windows rebooted 2027-01-02; driver 32.0.32031.5009, OS visible physical
66,739,012 KiB, free45,301,508 KiB and available commit43,862,124 KiB before
testing. Three 1s GPU utilization samples peaked 0.02%; no active GPU compute
training process. Existing agent/browser processes were not stopped.
No further driver or allocation-limit change, no over-limit allocation.
All results are from original official checkpoints, not independent learned
models, with quality against HIP 10.4 and 300 fixed+300 moving per mode.

### Sear Steak pilots, fixed 100 samples/one pass

| Variant | GPU FPS | Sync FPS |
|---|---:|---:|
| Same-session Stage29 baseline | 945.62 | 863.12 |
| compactfused | 963.05 | 871.79 |
| compactfuseddepth | 955.56 | 817.81 |
| compactfusedshard | 961.98 | 862.76 |
| compactfusedkey | 875.32 | 775.16 |
| done | 925.48 | 844.55 |
| compactdone | 863.09 | 794.12 |

Every 10-frame fixed quality pilot had the same 34.1361dB. All compact routes
passed exact key checks for those 10 frames. Packed-key repair is slower
despite reduced key width; extra shared memory and bounded repair overhead
make it unsuitable here. All-done check slows the compositor on this
checkpoint; most tiles do not gain enough from early group termination.
The measured reductions do not imply those techniques are inherently slower
on other workloads or upstream hardware.

### Coffee Martini fixture extension

Inherited C++ Stage19 was intentionally Sear-only. Early Coffee attempts
failed closed at checkpoint/temporal identity gates before a frame submission.
The optional Stage30 caller now accepts exactly the historical Coffee LFS SHA
6db0935bb1efd0f5a773b2ee3c3bc799d36af4974b2d83a4421d9ce133d13c85 (665,116
points, recorded independently in RESULTS_OFFICIAL_CPS_JA.md). Freeze the
local original camera JSON, GT SHA, normalized G/C/O, scalar double temporal
index SHA, point count and verify all inputs across HIP and Vulkan; Stage19
default remains Sear-only. test_stage30_input is CPU-only, no driver linkage.
Coffee temporal bin peak 217,533 candidates. No duplicated dataset created.

Coffee 100-frame pilots: base 726.53GPU/635.04sync, direct fused
728.87/668.79, stripe 729.85/678.57; same 10-frame quality28.6763dB.
The 100-frame results do not establish stable speedups.

### Full benchmark: 5 passes x289 measured, 600 quality frames per mode

| Official scene | Mode | Fixed GPU FPS | Fixed sync FPS | Moving GPU FPS | Moving sync FPS | Fixed PSNR |
|---|---|---:|---:|---:|---:|---:|
| Sear Steak | Stage29 fresh | 946.029669 | 835.159945 | 948.570665 | 855.093035 | 34.12314574 |
| Sear Steak | compactfused | 956.688608 | 856.956165 | 957.070519 | 861.200931 | 34.12314574 |
| Coffee Martini | Stage29 fresh | 726.812425 | 661.822250 | 732.521064 | 664.617743 | 28.75682605 |
| Coffee Martini | compactfused | 729.030671 | 661.491650 | 734.393383 | 668.940075 | 28.75682605 |

All eight 300-frame trajectory/mode checks (2 scenes ×2 modes ×2 paths)
pass the predeclared reference quality gate. HIP fixed PSNR Sear34.12986255,
Coffee28.75882581. Candidate fixed mean RMSE against HIP0.0002350250 and
0.0002868865 respectively; moving0.0002350757 and0.0002856563. No overflow,
finite pixels and matching normalized model, camera path, 300 HIP frames.
Candidate exact compact key/order validation: Sear256,351,407 keys,
Coffee339,414,781, total595,766,188. Both variants maintain full 128-bin
geometry residency: Sear1,316,740,536 bytes, max block42,948,936;
Coffee1,956,954,384 bytes, max block62,616,312, under the 128MiB per-block
policy and 2GiB single-allocation implementation cap.

The compactfused fixed GPU/sync change is +1.127%/+2.610% for Sear and
+0.305%/-0.050% for Coffee. Moving +0.896%/+0.714% and
+0.256%/+0.650%. **Both fail the existing >3% fixed GPU and synchronized
adoption gate.** Stage29 remains accepted. Keep experimental variants
explicit, do not claim a production speedup. The timing reference here is
the fresh same-session Stage29; compared to the prior Stage29 Sear result
945.014492/826.362768, GPU variation is +0.107% and sync +1.06%.
Do not attribute this change solely to the 64GB UMA setting.

Sear fixed project/sort/compose ms: 0.264859/0.260487/0.531704 baseline
versus 0.259389/0.263305/0.522578 fused. Coffee fixed:
0.401564/0.288730/0.685577 versus0.403771/0.291089/0.676824.
The eliminated intermediate scatter does not beat the accepted sharded
sort itself: prefix plus fused sort costs about the same, while compact
compositor slightly reduces bandwidth/locality cost. Later optimization
requires structural, measured projection/compose changes rather than
another arbitrary short-key or packet tweak. Actual per-stage GPU timestamps
and all pass timings are in stage30_vulkan_summary.json.

No noncommercial source footage, model checkpoint, binary, raw render, or
private learning code is distributed. GPU was released after the two-scene
gate; no further GPU experiments launched.
