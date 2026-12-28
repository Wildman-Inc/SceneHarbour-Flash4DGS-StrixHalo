
# Stage 19: Python/DLL versus standalone C++ timing analysis (2026-12-28)

All numbers below use the original author Sear Steak CPS, fixed cam00, 1352x1014, four passes of 289 timed frames per session. GPU-event and synchronized wall timers are distinct. C++ mode 4/0 denotes stable reduced-bit sort with blend 0; mode 4/1 is a different exact compositor. The RX pooled C++ result includes three clean mode 4/0 sessions, one initial and two later, pooled by mean latency. The Python and C++ sessions were separate, not randomized cross-language A/B.

| GPU / configuration | Python GPU FPS | C++ GPU FPS | Change | Python plain sync | C++ plain sync | Change |
|---|---:|---:|---:|---:|---:|---:|
| RX 6900 XT mode 4/0 |841.99|857.81|+1.88%|648.46|696.21|+7.36%|
| RX 6900 XT mode 4/1 |878.51|848.77|-3.38%|716.18|674.99|-5.75%|
| Radeon 8060S mode 4/0 |522.01|527.08|+0.97%|477.46|497.57|+4.21%|

RX mode 4/0 event-wall: 681.38 -> 712.34 FPS (+4.54%); mode 4/1 739.73 -> 698.99 (-5.51%). The apparent comparison of Python mode 4/1 878.51 with C++ pooled mode 4/0 857.81 mixes two compositors. The separate native mode 4/1 result is nonetheless slower in this particular session: no language effect is established. 8060S C++ first GPU run was 505.42 (-3.18%) but repeat was 550.70. Both exact reference gates are preserved, so altered PSNR is not the explanation.

## Observed implementation and bottlenecks

- The old Python timed loop is a thin ctypes wrapper around the already-native stage18_render in stage18_inference_dispatch.hip; it forwards resident Torch tensor pointers and current stream in one call per frame. The new standalone executable includes the same HIP dispatch source and uses persistent device buffers. Python is not doing per-pixel or per-Gaussian rendering arithmetic. Asset loading, NPZ normalization, camera preparation, decoded GT and output readback are outside both timing loops; replacing them cannot increase measured draw FPS.
- Both mode 4 paths do projection/count, rocPRIM inclusive scan, a D2H transfer of the final pair count (8 bytes), and hipStreamSynchronize before tile emission, reduced-bit radix sort and compose. The data-dependent synchronization is a latency barrier, not a bandwidth issue. Median reserved pairs are 555,679. The default stream in native vs Torch current stream, independent EXE vs DLL code generation, allocator/address layout, HIP runtime context and thermal/power/clock state may affect timing. No isolated measurement establishes which explains the mode 4/1 decline.
- Blend 0 launches compose_packed<16>; blend 1 launches stage14_compose_exact<16,256,true>. Different early termination/occupancy and variable tile workload can affect observed throughput, even with identical pixels and sorted keys. The RX native mode 4/1 GPU passes 888.62, 857.46, 829.70, 822.46 FPS vary within one session; no synchronized clock or temperature trace was recorded, so do not assert throttling. Previous Python 4/1 standalone GPU throughput was 817.05 FPS, versus paired 878.51, also showing session/protocol variability. GPU event span includes host-side count readback stalls between launches.
- On RX mode 4/0 the event-wall minus GPU-event interval is ~0.238 ms (C++) vs ~0.280 ms (Python). This gap includes host/event/driver/sync overhead, not isolated interpreter time or Zen 2 CPU IPC. The RX C++ plain sync frame latency is 1.436 ms; GPU event time is 1.166 ms; they are separately timed. A rough 0.27 ms difference is not proof of a CPU bottleneck. End-to-end display latency is not measured.

## Recommended controlled experiment (not yet run)

1. Use identical original data, 4/0 and 4/1 independently, same runtime DLL/compiler and flags, same stream semantics; randomized alternating Python/EXE sessions (e.g. ABBA), quality gates, repeated timings at stable clocks, temperature and no other GPU workload. Compare the same isolated stage18 kernel binary from standalone C++ and Python to distinguish wrapper from device code generation.
2. Profile projection/count/scan, 8-byte host wait, emission, radix sort, range generation and compositor separately; record GPU and CPU timeline, memory bandwidth, kernel occupancy and clock/temperature. Include plain synchronized frame time and separately event interval. Avoid analogizing to author RTX 4090 wall rates as identical instrumentation.
3. Evaluate an exact GPU-driven count/sort design, bounded tile buckets and safe buffering/overlap (not merely fixed-size padded global sort, which Stage 19 mode 8 already rejected as slower). Tune blend and wave/tile configurations against quality parity and stable cross-session performance; no quality or ordering relaxation. C++ native remains the production path; Python serves as the known reference/profiling harness.

No code or model changed in this analysis. Source references: stage19_native.hip, stage18_inference_dispatch.hip/.py, rdna_stage14_inference.hip, stage14_inference_bench.py, README_STAGE18_OFFICIAL_RDNA2.md, README_STAGE19_NATIVE_RDNA2.md, README_STAGE19_NATIVE_WMMA.md. No raw checkpoint, data or user workload logs included.

