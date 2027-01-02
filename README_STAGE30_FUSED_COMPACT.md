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
