# Stage27 — RDNA3.5 ISA-targeted sorting, compact pairs and adaptive tile scheduling

## Primary architecture sources and design mapping

The AMD RDNA3.5 ISA Reference Guide PDF endpoint returned HTTP 401 when downloaded directly; the older official AMD PDF URL redirected to the documentation portal. The section text and pagination below were verified from AMD's indexed PDF pages (PDF page number and printed page differ by nine). No complete offline PDF was available; do not infer a whole-document review.

- [RDNA3.5 ISA section 3.3.2.1, printed p.17 (PDF p.26)](https://docs.amd.com/api/khub/documents/UVVZM22UN7tMUeiW_4ShTQ/content#page=26): VGPR allocation granularity differs by hardware and wave mode. Reducing VGPR from 18 to 16 is useful, but not proof of occupancy uplift unless it crosses the actual device's allocation boundary.
- [Section 5.7, PDF p.53](https://docs.amd.com/api/khub/documents/UVVZM22UN7tMUeiW_4ShTQ/content#page=53): outstanding memory operations/atomics have different wait counter categories. Vulkan compute-to-compute and write-to-indirect barriers are retained at stage boundaries; an atomic reservation alone does not publish accompanying buffer writes.
- [Section 7.6, printed p.70 (PDF p.79)](https://docs.amd.com/api/khub/documents/UVVZM22UN7tMUeiW_4ShTQ/content#page=79): dual-issue VALU has independence and register bank restrictions and is wave32-only. No claim of VOPD from DPP instructions.
- [Section 7.7, printed pp.71–73 (PDF pp.80–82)](https://docs.amd.com/api/khub/documents/UVVZM22UN7tMUeiW_4ShTQ/content#page=80): DPP8 swizzles within eight lanes; DPP16 provides row/quad patterns including XOR controls; masks and active-lane state constrain correctness. Wave compare-exchanges were specialized to constant XOR and quad swaps; padded sentinel lanes participate.
- [Section 12.1.1, printed p.121 (PDF p.130)](https://docs.amd.com/api/khub/documents/UVVZM22UN7tMUeiW_4ShTQ/content#page=130): LDS bank conflicts serialize accesses and reduce bandwidth. SoA depth/slot arrays and wave histograms with padded stride are tested rather than assuming AoS is optimal.
- [Section 12.5.2, printed pp.130–131 (PDF pp.139–140)](https://docs.amd.com/api/khub/documents/UVVZM22UN7tMUeiW_4ShTQ/content#page=140): indexed DS permutes exchange data among 32 lanes; inactive sources/control masks matter. Actual old Vulkan sorter used DS_BPERMUTE; constant shuffle/quad replacement maps to VALU DPP.
- [GPUOpen RDNA Performance Guide, Compute shaders section](https://gpuopen.com/learn/rdna-performance-guide/#compute-shaders): wave32, coalesced access and LDS banking motivate SoA and lower unnecessary data movement.
- [GPUOpen Occupancy explained, Theoretical and Measured Occupancy](https://gpuopen.com/learn/occupancy-explained/): register allocation granularity and LDS/dispatch size constrain resident waves; we report resource usage and measured time, not an unsupported occupancy percentage.
- [AMD FidelityFX Parallel Sort 1.3, technique](https://gpuopen.com/manuals/fidelityfx_sdk/techniques/parallel-sort/#the-technique): RDNA-oriented blocked counting, reduction, prefix and scatter; eight 4-bit iterations for 32-bit keys. The original [MIT repository](https://github.com/GPUOpen-Effects/FidelityFX-ParallelSort) is a reference, not copied into this GLSL. Our hierarchical per-tile sort is independent and uses full depth and slot ID; 8-bit passes sort 19-bit slot in 3 and full 32-bit depth in 4, 7 total. Depth-only radix uses four 8-bit or eight 4-bit passes and exactly repairs equal-depth slot order. Local stable rank from ballot and per-wave histogram is expressed independently; no AMD source copying.

## Implemented structures

1. Constant-index wave32 bitonic compare-exchange, quad/DPP and separate depth/slot LDS arrays; original geometry, exact unsigned depth bits and slot ordering unchanged.
2. Compact tile count (8 waves / eight tiles), exclusive scan of per-block counts, scatter into a contiguous 64-bit exact depth/slot stream with tile offsets (2,097,152-pair capacity; overflow fails closed). Read and sort local tiles from this stream and consume in compositor. Host validation checks every tile prefix, original sharded membership and exact lexicographic key order for every quality frame; GPU copies to cached host RAM only in validation. No timed readback.
3. Stable tile-local radix, 4-bit and 8-bit, with ballot-derived per-wave rank and padded local hist, small tiles <=256, fallback bitonic elsewhere. Depth-only variants sort full FP32 depth bits then reorder exact ties by slot, no key quantization.
4. Adaptive tile classification and compact indirect submissions: <=64 points uses one wave32 with two register keys/lane and exact slot-depth compare, larger tiles use 256 threads. This avoids dispatching eight waves for every small tile but adds classification and indirect stages.
5. User-selected Stage25 fast path remains available as control; no change in strict FP32 default.

## Actual compiled ISA

| Sort | VGPR | SGPR | LDS bytes | Scratch | DPP static lines | DPP moves | DS_BPERMUTE static instructions |
|---|---:|---:|---:|---:|---:|---:|---:|
| depth256wg | 18 | 30 | 16896 | 0 | 4 | 0 | 40 |
| isaquadsoa | 16 | 31 | 16896 | 0 | 40 | 36 | 0 |
| isacompactdepthonly | 13 | 33 | 16384 | 0 | 36 | 36 | 0 |
| isacompactradix4 | 28 | 31 | 19456 | 0 | 84 | 36 | 0 |

These are static instructions in actual Vulkan driver-reported gfx1151 ISA, not dynamic cycle counts or an occupancy measurement. Required shader subgroup size remains 32; driver executable metadata reports workgroup size 256 and is not claimed as physical wave width. Quad specialization eliminated 40 static DS_BPERMUTE instructions from this sorter and introduced 36 DPP moves, with VGPR use 18→16. The compact path also removes scattered depth loads from the sort phase.

## Full 600-frame gate and four-pass timing

| Mode | Fixed GPU FPS | Fixed sync FPS | Moving GPU FPS | Moving sync FPS | PSNR | Quality | Adopted |
|---|---:|---:|---:|---:|---:|---|---|
| packedcompact-big32unrollcached-isacompactdepthonly | 843.730 | 752.033 | 846.916 | 709.937 | 34.12314581 | PASS | no |
| packedcompact-big32unrollcached-isacompactradix4 | 674.905 | 613.008 | 675.103 | 609.086 | 34.12314581 | PASS | no |
| packedpipebranch32-big32unrollcached-isaquadsoa | 850.303 | 768.050 | 852.663 | 761.504 | 34.12314581 | PASS | no |
| packedpipebranch32-big32unrollcached-depth256wg | 845.269 | 762.956 | 848.137 | 760.583 | 34.12314581 | PASS | no |

All 4 modes passed unchanged: 300 fixed + 300 moving RGB float comparison against ROCm10.4 HIP, same original CPS 1352×1014, exact model and camera path SHA, no overflow, finite pixels. Fixed PSNR 34.12314581 dB, HIP 34.12986255, unchanged RMSE and sampled SHA vs Stage25. Moving GT unavailable. Four passes x289 each, initial 11 discarded, 1-second warmup. The 2 global compact modes further validated original tile shard membership, full unsigned depth/ID key and order against CPU sorts for all frames.

| Compact route | Fixed exact keys | Moving exact keys | Fixed peak | Moving peak |
|---|---:|---:|---:|---:|
| packedcompact-big32unrollcached-isacompactdepthonly | 128,474,155 | 127,877,255 | 438,003 | 436,746 |
| packedcompact-big32unrollcached-isacompactradix4 | 128,474,155 | 127,877,255 | 438,003 | 436,746 |

All 512,702,820 exact compact keys matched. 1,000 forced-depth-tie independent CPU algorithm cases also passed (test_stage27_key_order.py). The compact validation uses bulk copy to cached host RAM and CPU sort only on quality command buffers.

## Phase breakdown and rejection evidence (fixed, ms)

| Mode | Projection | Count | Prefix | Scatter | Sort only | Compose |
|---|---:|---:|---:|---:|---:|---:|
| packedcompact-big32unrollcached-isacompactdepthonly | 0.378332 | 0.004689 | 0.002243 | 0.156825 | 0.121570 | 0.521555 |
| packedcompact-big32unrollcached-isacompactradix4 | 0.378201 | 0.004635 | 0.002191 | 0.156899 | 0.418784 | 0.520979 |
| packedpipebranch32-big32unrollcached-isaquadsoa | 0.391607 | 0.000000 | 0.000000 | 0.000000 | 0.252794 | 0.531650 |
| packedpipebranch32-big32unrollcached-depth256wg | 0.392155 | 0.000000 | 0.000000 | 0.000000 | 0.258933 | 0.531967 |

In the compact depth-only variant, the sorter itself falls to ~0.122 ms, but scatter costs ~0.157 ms and count+prefix ~0.007 ms. Combined sort pipeline ~0.285 ms versus old ~0.259 ms. Compact 4-bit radix itself ~0.419 ms due repeated histograms/ranks/barriers. Therefore compaction/scatter—not the global prefix scan—is the bottleneck in this particular design. Adaptive class dispatch also fails to deliver material throughput improvement in preliminary tests.

## Exploratory pilots (100 sampled frames, one pass; not full-gate timings)

| Candidate | GPU FPS | Sync FPS | Projection ms | Sort pipeline ms | Compose ms |
|---|---:|---:|---:|---:|---:|---:|
| pilot_isaunroll | 851.75 | 761.78 | 0.391 | 0.251 | 0.532 |
| pilot_isaquadsoa | 851.65 | 778.46 | 0.391 | 0.252 | 0.531 |
| tie_isadepthonly | 851.65 | 753.81 | 0.394 | 0.248 | 0.532 |
| pilot_isaquad | 851.40 | 765.58 | 0.391 | 0.251 | 0.532 |
| adaptive | 850.92 | 753.23 | 0.394 | 0.251 | 0.530 |
| pilot_depth256wg | 845.69 | 728.69 | 0.391 | 0.258 | 0.533 |
| tie_isacompactdepthonly | 845.54 | 757.67 | 0.378 | 0.284 | 0.521 |
| pilot_isasoakey | 845.52 | 765.82 | 0.396 | 0.253 | 0.533 |
| compact_isacompact | 841.78 | 751.03 | 0.378 | 0.289 | 0.521 |
| pilot_isaquadsoa128 | 837.30 | 762.89 | 0.391 | 0.272 | 0.531 |
| compact_isacompactsoa | 836.61 | 764.03 | 0.382 | 0.292 | 0.521 |
| pilot_isaquadsoa64 | 786.10 | 700.97 | 0.390 | 0.351 | 0.530 |
| tie_isaradixdepth4 | 761.21 | 703.31 | 0.398 | 0.386 | 0.530 |
| tie_isaradixdepth8 | 724.96 | 655.03 | 0.390 | 0.460 | 0.530 |
| radix_isaradix4 | 706.31 | 612.92 | 0.390 | 0.496 | 0.530 |
| radix_isacompactradix4 | 675.49 | 615.70 | 0.377 | 0.582 | 0.521 |
| radix_isaradix8 | 646.42 | 590.68 | 0.395 | 0.622 | 0.530 |
| radix_isacompactradix8 | 632.27 | 583.46 | 0.377 | 0.684 | 0.520 |


## Conclusion and next design

No candidate passed the pre-established >3% fixed GPU and plain synchronized improvement bar relative to the same-session Stage25 control; do not switch production mode. Keep Stage25's certified initial 352.209 official-CPS HIP GPU-span baseline ratio 2.401× (Stage22 baseline caveat), fixed 845.58/762.58 and moving 848.19/761.26 GPU/sync. Updated external RTX4090 3704 FPS benchmark is synchronized wall and not identical to GPU timestamps.

Measured 428,247 pairs/frame (fixed average; 438,003 peak). A full global 64-bit radix lower-bound streaming traffic is ~109.6 MB/frame with 16 four-bit passes; at 273 GB/s even ideal streaming ~0.402 ms, greater than existing local sort before histogram or synchronization. Eight 8-bit passes ~54.8 MB/~0.201 ms, still substantial. Tile-prefix approach avoids including tile bits in local key; exact 19-bit slot/full32 depth within implicit tile range. The measured 4-bit local radix is slower, despite identical keys. Do not claim AMD FidelityFX throughput applies directly to these small, uneven per-tile lists.

Next high-value redesign: **fuse compact scatter and local sort output** so compact stream is written sorted once, eliminating measured 0.157 ms middle stream. A per-tile wave-cooperative compact loader from existing shard counts, then local DPP sort, writes directly to prefix offsets, or derive per-splat valid tile masks during projection and a hierarchical block allocator to emit compact pairs once. Keep capacity and precise depth/slot ordering. The prefix itself is only ~0.002 ms; focus on memory traffic and avoiding repeated read/scatter. Test first as isolated 428k-pair microbenchmark, then whole 600-frame quality/4-pass gate. Preserve same 32-shard reference to distinguish pipeline allocation changes from sorting gains. A structural change in projection and composition is still required to approach the illustrative 1332 FPS FP32-ratio target. No theoretical occupancy or bandwidth utilization asserted without hardware counter evidence.

Build using build_stage21_vulkan.ps1 with the Vulkan SDK; run_stage27_compare.ps1 -Data <authorized local original official checkpoint/camera/GT> repeats the four-mode full gate. [stage27_vulkan_summary.json](stage27_vulkan_summary.json) includes all detailed pilot diagnostics, per-phase timing, verification counts, and ISA statistics/samples. No non-commercial checkpoint/data, compiled shaders or raw videos in this public repo.
