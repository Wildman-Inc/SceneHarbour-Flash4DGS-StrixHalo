# Stage22: rejected Vulkan tile optimizations (2027-01-01)

The validated Stage21 default remains unchanged. Twelve tests (baseline plus eleven candidates), 100 evenly sampled official Sear Steak frames from cam00, 1352x1014, original CPS SHA 99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077, 32 shards, first 11 excluded, one pass. Pilot only: not a full 600-frame HIP comparison. See stage22_vulkan_summary.json for raw metrics. Fused64 overlapped CPU compilation and is not a definitive throughput measurement.

| Candidate | GPU fps | Sync fps |
|---|---:|---:|
| wave (baseline) | 658.58 | 604.95 |
| small64 (two register keys/lane) | 663.39 | 605.72 |
| direct64 (no LDS in short lists) | 661.55 | 600.91 |
| small32 | 658.01 | 606.65 |
| direct32 | 652.53 | 599.34 |
| direct128 | 650.88 | 585.60 |
| payload128 | 633.24 | 581.65 |
| direct256 | 608.84 | 555.28 |
| payload64 | 589.80 | 547.91 |
| payload0 | 510.65 | 477.01 |
| fused32 | 408.04 | 380.58 |
| fused64 | 353.01 | 328.34 |

All sampled PSNR 34.1339 dB; no claim of all-pixel parity. The largest speed gain 0.73% was insufficient to justify adoption. 54.6% of tiles have <=64 splats, yet small-list merge and direct loads barely change throughput. Extra global payload bandwidth worsens the result. Fusing with per-thread two-pixel composition performs poorly.

## Next: paired row-conic blend

Reference: Apache-2.0 [upstream revision 2e8404a](https://github.com/laputazz/Flash4DGS/tree/2e8404a71f305029bb67240d541107ef3fcdf8d4), rasterizer/csrc/rasterizer/tile_power.cuh and forward.cu. The latest author implementation factors the conic using Cholesky and precomputes eight row-specific coefficients for each tile, evaluates two adjacent splats using packed half2 FMAs, scales FP16 transmittance to 128, computes weight in half, accumulates FP32 RGB with FMA, and pipelines chunks. It is not equivalent to Stage21's rejected half RGB packing. Test FP32 row factors first, then native half2 conic with FP32 transmittance, then scaled half transmittance/weight. Preserve depth tie order, cutoff, bounds, and the original CPS. Full 300 fixed plus 300 moving frame quality comparison and four timing passes are necessary before adoption. Other author advantages include cooperative pair reservation and compact ellipse walk; those can be investigated after the compose bottleneck (Stage21 0.818 ms of 1.520 ms).

The author's FPS script synchronizes CUDA before/after each frame; report synchronized wall times separately from GPU timing. Stage21 fixed GPU 657.99 and plain sync 602.88 FPS; RTX 4090 v2 reference 3704 FPS is not an interchangeable GPU-time measurement. The theoretical FP32 peak ratio 29.7/82.6=35.96% is illustrative, not an upper bound: native half2, memory throughput and RT/graphics scheduling differ.

For historical speedup graphs, the earliest official same-checkpoint fixed-camera HIP baseline GPU span was 352.209 FPS (6871ad8, baseline_v2.json, RDNA CPS v2, ROCm 10.2, 1156 measured frames). Stage21 is 1.868x this historical baseline; the early two-pass count/emit mismatch on nine frames was subsequently corrected, with a 454.77 FPS corrected baseline. These must not be mixed with the early independent model at 215 FPS.
