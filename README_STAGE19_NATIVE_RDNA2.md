# Stage19 native C++ on Radeon RX 6900 XT (gfx1030)

## Port scope

This port is based on Stage19 native C++/HIP commit 83ed442 and uses the exact same **original author Sear Steak CPS** (not SceneHarbour independently trained weights). Only conditional RDNA2 compilation and optional blend selection are added. The original Stage19 gfx1151 path is preserved. Explicit compile flag STAGE19_NO_WMMA=1 excludes rocWMMA's header/device code and runtime rejects --wmma-gate on gfx1030. No RDNA3.5 WMMA instructions are falsely attributed to RDNA2.

Local existing RX6900XT Windows environment: Ryzen Threadripper 3990X, 64c/128t, 16GB GPU, ROCm10.0/HIP7.15.26333, driver as documented in README_STAGE18_RDNA2. No global SDK, driver, power, registry, affinity, or package setting changed. C++ executable requires existing ROCm HIP runtime DLLs on process PATH; it does not invoke Python, Torch, ctypes or a DLL dispatch wrapper. The build uses a private ignored local cmath-compatible header overlay only where required by installed MSVC14.52 / LLVM23.

```powershell
./build_stage19_native_rdna2.ps1
# In this shell only, point PATH to the existing ROCm runtime bin directory.
$env:PATH = "$rocmRuntimeBin;$env:PATH"
$data = <local directory containing cps_export.npz, cameras.json, cam00_rgb_1352x1014.npy>
./outputs/stage19_native_rdna2/stage19_native_rdna2.exe $data outputs/stage19_native_rdna2/native_mode40_initial.json
# Optional repeat only with GPU idle:
./outputs/stage19_native_rdna2/stage19_native_rdna2.exe $data outputs/stage19_native_rdna2/native_mode40_repeat.json --timing-only
# Optional blend1 is exposed but NOT validated as a complete clean native run here:
./outputs/stage19_native_rdna2/stage19_native_rdna2.exe $data outputs/stage19_native_rdna2/native_mode41.json --blend 1
```

If ROCm was installed via AMD Python wheels, the runtime bin directory is _rocm_sdk_core/bin inside the installed wheel location; the executable itself requires no Python interpreter. Use the same existing runtime, no global PATH modification. Original model/GT data must be obtained and used under author and dataset terms (Neural 3D Video CC BY-NC 4.0), local only.

## Exact identity and quality

Native C++ validates original author NPZ SHA256 99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077, camera JSON 8e4c31672af8e3e884f3d45ee1c0b057083eb3ff6324c3d79e1a3826b275b052, GT NPY 1e46dea84611e169ea4a1eabc02c1bb3d4188e628eb624366ea8fffedc03fd27. NPZ direct numeric reading, official FP64 covariance normalization, temporal bins, rendering, sync, and quality all in C++.

Normalized G/C/O (450886 points,1490111 coefficient rows) are byte-identical to both prior Python hardware runs and gfx1151 native C++:
- G b60bba0ab4d7c1727df8610fd9bafe1798714559fb9323b3855d91eddf774643
- C 03b9e997b08d5d5971e9a4bcc29ec3a73a156f53265f941e849e154cf2f752bf
- O 68fcebb432a58362c833dc7a685ce0a5697ecbb818fbbe9a9c5548aa514f3501

All 300 fixed cam00 frames 1352×1014 full packed RGB/key exact between native mode0 and mode4; synthetic 257 equal-depth ties and forced capacity overflow exact. PSNR **34.1298628722 dB**, RGB8 **34.1152005009 dB**. Strix native 34.1298625499/34.1152002040, numerical difference below 3.3e-7 dB. Cross-architecture sampled raw RGB and sorted valid-key SHA256 for frame0/150/299 all exactly equal. This is a sampled cross-device byte comparison plus each device's full per-device parity gate, not a claim all 300 device-to-device bytes were individually hashed.

## Comparable native timings

Same 300 draw timestamps, 4 passes ×289 after first 11 discard, 1-second paired warmup, alternating order. Plain synchronized wall FPS closest to author synchronized draw time, not GPU event FPS. GPU stream interval can include host stalls; event-wall includes event record/sync and host dispatch. No input upload, GT decode, output readback, model prep, display or other work timed. No caching of output.

| Session / configuration | Plain sync FPS | GPU event FPS | Event-wall sync FPS |
|---|---:|---:|---:|
| Strix native first stable mode4/0 |478.008|505.415|458.709|
| Strix native repeat stable mode4/0 |518.803|550.695|503.593|
| RX native initial full-key mode0 |644.972|844.772|709.802|
| RX native initial stable mode4/0 |682.451|853.165|702.809|
| Prior RX Python paired stable mode4/0 |648.461|841.992|681.383|

RX native exact same mode4/0 compared to Strix separate native sessions: **1.32–1.43× plain synchronized**, **1.55–1.69× GPU event**, **1.40–1.53× event-wall**. The range reflects both Strix sessions, not cherry-picked single best speed. Relative to the prior RX Python session, native plain +5.24%, GPU +1.33%, event-wall +3.14%; separate run variance means no isolated C++-only speedup guarantee. RX native stable sort vs same-run native full-key +5.81% plain, +0.99% GPU, −0.99% event-wall. Do not characterize this as a universal gain; wall/event timing sessions differ. Median reserved pairs 555,679. Native stable mode4/0 plain p95 1.7276ms, GPU p95 1.3316ms, event-wall p95 1.6242ms.

Published author paper/updated benchmark (1,930 and subsequently reported 3,809 FPS on RTX4090) uses externally reported synchronized draw methodology; updated checkpoint identity not confirmed as same downloaded original. It is not valid to equate author wall FPS with our GPU event rates.

## Contention and exclusions

A second mode4/0 timing-only session completed but is **not an uncontended benchmark**: during event passes an unrelated user workload consumed ~93–98% GPU compute; native base event GPU passes fell as low as 43.0FPS. Full second session measurements are included only in diagnostic aggregate with explicit invalid-for-comparison flag, not used as chart bars or averaged with the valid initial run. Its mode4 numbers plain636.574, GPU550.278, event-wall432.116. Optional mode4/1 launch was canceled before completion to avoid competing with the active user workload; no native mode4/1 result is claimed. No unrelated jobs were stopped or modified. Further repetition requires a genuinely idle GPU. Earlier Python mode4/1 results remain separate and unchanged.

Native result JSON is local ignored under outputs/stage19_native_rdna2. Sanitized aggregate `stage19_native_rdna2_summary.json` contains only benchmark numbers and content hashes. No video, checkpoint, dataset, raw camera, executable, DLL or private paths included.

## Uncontended follow-up (2026-12-28, 22:30 JST)

After the user's existing rendering workload ended, four low-utilization preflight samples showed no Angelo process. Two full native mode 4/0 sessions and one separate mode 4/1 session were completed with the same executable SHA-256 abcc85e6fab9b7fcc6df19332b061f942d283c301dd00e3216998d131471469b, original author CPS, camera and ground truth. Sparse background GPU counter samples showed no Angelo process and at most 1.10% competing sampled engine activity; sampling is not continuous. No user workload was stopped. Every session independently passes all 300 per-device RGB/key gates and returns exactly 34.1298628721542 dB float PSNR and 34.1152005009404 dB RGB8 PSNR.

| Session | Plain sync FPS | GPU event FPS | Event-wall FPS |
|---|---:|---:|---:|
| Initial mode 4/0 | 682.45 | 853.16 | 702.81 |
| 22:31 mode 4/0 repeat A | 698.64 | 856.18 | 711.89 |
| 22:32 mode 4/0 repeat B | 708.03 | 864.16 | 722.59 |
| **Mode 4/0 pooled (3 sessions)** | **696.21** | **857.81** | **712.34** |
| 22:33 mode 4/1 (separate) | 674.99 | 848.77 | 698.99 |

Each timer includes 1,156 frames per session; the three-session aggregate is 3,468 frames per timer, pooled via mean frame latency (not arithmetic FPS or peak selection). Mode 4/1 is separate and not pooled; mode 4/0 is retained for the like-for-like chart. Previously contended results are excluded. The plain vs GPU-event timer gap includes CPU/driver dispatch and synchronization, but does not isolate the 3990X's Zen 2 architecture or prove a CPU-only bottleneck. Updated author-reported RTX 4090 FPS remains a different renderer and documented timer scope, with its exact updated checkpoint identity unconfirmed.
