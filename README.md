# SceneHarbour: Flash4DGS-inspired Strix Halo research

**Independent 4D Gaussian reconstruction and HIP rasterization on AMD Ryzen AI Max+ 395 (Strix Halo / RDNA 3.5).**
Experimental project by [Wildman Inc.](https://wildman.co.jp/) for SceneHarbour spatial capture research.

> **Research preview, not an official port.** This implementation is independently written from published mathematical descriptions and does not copy or execute the authors' source code; independent training does not use pretrained weights. An optional, separate numeric-checkpoint interoperability benchmark uses the authors' published weights locally for noncommercial research and consults the public serialization conventions. It is **not a formally established legal clean-room implementation**, a patent clearance, a drop-in reproduction of the original backbone, or an AMD-endorsed project. Third-party dependencies have their own terms.

## Stage 29: memory-budgeted Vulkan geometry residency (2027-01-02 JST)

On Radeon 8060S (Ryzen AI Max+ 395 integrated GPU), optional camera-independent
bin-local geometry residency achieved **945.01 GPU / 826.36 synchronized FPS
fixed**, **948.05 / 829.09 FPS moving**, at 1352×1014 and fixed 34.12315 dB.
The original official Sear Steak checkpoint, 600 full-frame quality checks
against HIP 10.4 and five passes x289 samples per trajectory passed. All frames
still project, bin, sort and composite. The selected cache uses 1.3167 GB in
32 independent allocations, peak 42.95 MB each; safe dynamic budget fallback.
This is 2.683× the historical 352.209 GPU-FPS HIP simple-port baseline,
not a matched RTX4090 timer comparison.
Use `--project big32unrollcached --sort depth256wg --compose packedpipebranch32 --geometry-cache 4`.
Stage25 remains the low-memory/default path.

[Stage29 geometry design and validation](README_STAGE29_GEOMETRY.md) ·
[Geometry measurements](stage29_geometry_summary.json) ·
[Matched Radeon driver 26.11.2 vs 26.12.1](README_STAGE29_DRIVER.md) ·
[Stage28 temporal-cache experiment](README_STAGE28_MEMORY.md) ·
[Stage27 RDNA3.5 sorting experiments](README_STAGE27_RDNA35.md).

## Stage 19: standalone C++/HIP inference on RDNA 2 and RDNA 3.5 (2026-12-28 JST)

Native executable reads the authors' original Sear Steak 7k CPS NPZ, camera JSON and local RGB NPY, performs FP64 model normalization, builds temporal candidate lists, manages persistent GPU buffers, renders and evaluates quality without Python/Torch/ctypes in the executable. Both AMD GPUs have byte-identical checkpoint and normalized G/C/O hashes. All 300 held-out frames are RGB and valid packed-key identical against each local exact reference; cross-device raw RGB/key hashes agree on sampled frames 0/150/299. The separately trained Stage 18 model remains unchanged.

| Native stable mode 4/0, 1352×1014 | GPU event FPS | Plain synchronized wall FPS | Event-wall FPS | RGB float PSNR |
|---|---:|---:|---:|---:|
| RX 6900 XT (2020, RDNA2), three clean sessions pooled by mean latency | **857.81** | **696.21** | **712.34** | 34.12986 dB |
| Radeon 8060S (RDNA3.5 iGPU), two sessions pooled by mean latency | **527.08** | **497.57** | **480.10** | 34.12986 dB |
| 8060S initial session | 505.42 | 478.01 | 458.71 | 34.12986 dB |
| 8060S repeat session | 550.70 | 518.80 | 503.59 | 34.12986 dB |

Each session: four passes of 289 measured frames (11 discarded per pass). RX contended repeat excluded; two later clean mode 4/0 repeats and the initial clean run are pooled. The separate mode 4/1 follow-up is documented in the RX report; only like-for-like mode 4/0 is shown. GPU event and synchronized host wall timing are separate. Native deployment removes Python overhead but not necessarily all host/driver/sync costs; session variability precludes claiming a large causal C++-only speedup. WMMA was implemented and actual gfx1151 instruction emission confirmed; approximate projection failed exact parity and conservative exact WMMA offered no throughput gain. Default mode 4 remains vector FP32, with WMMA diagnostics opt-in on RDNA3.5 and excluded on RDNA2.

The [updated upstream Sear Steak result](https://github.com/BinCVER/Flash4DGS/blob/2e8404a71f305029bb67240d541107ef3fcdf8d4/README.md#results) is 3,809 FPS / 34.17 dB on RTX 4090 (original [paper v1 Table 12](https://arxiv.org/html/2612.30011v1) 1,930 FPS / 34.17 dB). Its [documented benchmark](https://github.com/BinCVER/Flash4DGS/blob/2e8404a71f305029bb67240d541107ef3fcdf8d4/scripts/benchmark_fps.py) uses CPS/frozen draw with host wall time and CUDA synchronization. These are author-reported results, differing renderers, hardware and timer scope; updated checkpoint hash equality and timed Tensor Core utilization are not established. AMD comparisons match exact original CPS hashes only across the AMD devices.

[Native Strix implementation and WMMA analysis](README_STAGE19_NATIVE_WMMA.md) · [Native RX 6900 XT port and measurement](README_STAGE19_NATIVE_RDNA2.md) · [Strix aggregate](stage19_native_summary.json) · [RX aggregate](stage19_native_rdna2_summary.json).

## Stage 19 native C++ with the independently trained Stage 18 model (2026-12-28 JST)

The original Stage18 checkpoint is now loaded and normalized directly in C++ and benchmarked on both Radeon GPUs at the same independent heldout cam00 (not the authors' CPS camera). Same model/normalized G/C/O/canonical camera hashes; all 300 local RGB/key parity gates pass, and 3 sampled cross-device RGB/key hashes agree. Mode4/0 (two sessions pooled by mean latency): RX 6900 XT **953.19 GPU FPS / 710.11 plain sync / 34.027901 dB**; Radeon 8060S **494.55 GPU FPS / 520.45 plain sync / 34.027901 dB**. RX had interactive browser/UI 3D activity, no competing compute observed in sparse samples. Separate PY/DLL and native mode4/1 results and caveats: [native independent model benchmark](README_STAGE19_NATIVE_INDEPENDENT.md).

## Current Stage 18: independent full-resolution training exceeds 34 dB (2026-12-28 JST)

Stage 18 is the preferred quality/throughput checkpoint in our Strix Halo research. It refines the independently trained Stage 15 model with a conservative contribution-aware 2% prune and 250 additional low-learning-rate updates. Inspired by [Fast4DGS](https://arxiv.org/abs/2612.21437) and [Prog4DGS](https://arxiv.org/abs/2612.33815), it ranks actual compositing contributions and residuals, protects poorly observed/short-duration Gaussians, and vetoes local image degradation on training-only observations. The 300-frame held-out camera is used only after candidate selection. All checkpoints and Neural3DV noncommercial data remain local; only research code and aggregate metrics are distributed.

| Sear Steak, held-out cam00 × 300, 1352×1014 | RGB float PSNR (dB) | GPU stream FPS | Synchronous E2E FPS | Gaussians |
|---|---:|---:|---:|---:|
| Stage 14 (throughput-oriented) | 30.9136 | 653.41 | 596.93 | 439,472 |
| Stage 15 (official-aligned independent recipe) | 33.8790 | 517.17 | 482.93 | 795,611 |
| Stage 16 (SO(4), rejected) | 33.8597 | 428.27 | 393.56 | 1,611,728 |
| Stage 17 (appearance-only, rejected) | 33.7415 | 525.47 | 492.51 | 795,611 |
| **Stage 18 (preferred independent model)** | **34.0279** | **524.61** | **488.94** | **779,726** |

Stage 18 exceeds 34 dB in both RGB float and rounded RGB8 (34.0138 dB) and exceeds 500 GPU-stream FPS, but does **not** reach 500 sustained synchronized FPS. Versus Stage 15, held-out PSNR increases 0.1489 dB and synchronized FPS increases 1.25%, with 15,885 fewer Gaussians. The separate no-topology control was not evaluated on the held-out set; the quality gain is attributable to the combined refinement, not proven to arise solely from pruning. The paper reports 34.17 dB / 1,930 FPS for Sear Steak on RTX 4090; our earlier separate official-weight interoperability test measured 34.130 dB / 504.48 GPU-stream FPS. These are different training and timing contexts and must not be conflated.

**Optional exact inference dispatch:** stable prefix emission allows rocPRIM to skip the lowest 20 slot-ID bits while retaining full packed-key order. In a separate interleaved paired benchmark with the frozen Stage 18 model, fixed-camera plain synchronized FPS rose 467.35 → 475.77 (+1.80%), and continuously moving-camera FPS rose 412.39 → 427.30 (+3.61%). All 600 fixed/moving RGB frames and valid packed keys were bit-identical. Two individual fixed passes exceeded 500 FPS, but the four-pass mean did not. Those paired results are not additive with the historical timing above; timing drift was observed. Moving-view PSNR was not measured. Mode 4 is opt-in and the existing renderer remains unchanged.

[Stage 15 recipe](README_STAGE15.md) · [Stage 16 SO(4) and initialization](README_STAGE16.md) · [Stage 17 refit](README_STAGE17.md) · [Stage 18 refinement](README_STAGE18.md) · [Stage 18 aggregate results](reports/stage18_training_summary.json) · [Exact inference dispatch and paired results](stage18_inference_dispatch.md).

## Stage 18 on RDNA2 (Radeon RX 6900 XT, December 2020 launch)

The same independently trained Stage 18 checkpoint (identical SHA-256) was ported to the Radeon RX 6900 XT paired with a 64-core Zen 2 Threadripper 3990X. Exact stable radix prefix emission and the existing safe early-termination blend reached 34.0279 dB, with no RGB or valid sort-key discrepancies on 300 fixed and 300 moving-camera frames against the local baseline.

| Same Stage 18 Sear Steak checkpoint, 1352×1014 | GPU stream FPS | Event-wall synchronized FPS | RGB float PSNR |
|---|---:|---:|---:|
| Radeon 8060S (Strix Halo integrated GPU; RDNA 3.5) | 524.61 | 488.94 | 34.0279 dB |
| Radeon RX 6900 XT (2020 discrete GPU; RDNA 2) | **1,008.77** | **815.15** | 34.0279 dB |

Separate machine/run, same 4×289 legacy timing protocol and local model. The RDNA2 paired exact optimization improves fixed GPU/event-wall throughput by 16.88%/6.43%; moving by 16.43%/5.72%. The optimized fixed event-wall interval exceeds the GPU event interval by about 0.222 ms; host dispatch/driver/synchronization and PCIe readback may contribute, so the older CPU's IPC alone cannot be isolated as the cause. Rendering is GPU-resident; asset upload, display, and frame readback are excluded. These results are **not official paper-checkpoint benchmarks**. See [RDNA2 build and full analysis](README_STAGE18_RDNA2.md) and [sanitized numerical record](reports/stage18_rdna2_summary.json).

## Official Sear Steak checkpoint — cross-GPU comparison (2026-12-28 JST)

This **separate inference-only experiment** uses the paper authors' original 7k numeric CPS checkpoint (450,886 Gaussians), not the independently trained 779,726-point Stage 18 model above. The original checkpoint, three contiguous normalized arrays and camera JSON have identical SHA-256 values across the two AMD machines. Original checkpoint: [author HF](https://huggingface.co/laputazz/Flash4DGS); reference: [Flash4DGS Appendix D, Table 12](https://arxiv.org/html/2612.30011v1).

| Device/configuration | GPU stream / paper FPS | Event-wall sync FPS | RGB float PSNR |
|---|---:|---:|---:|
| RTX 4090 / original paper, author-reported | 1930 | not reported | 34.17 dB |
| RX 6900 XT (2020 launch), RDNA2 HIP mode 4/1 | **878.51** | **739.73** | 34.129865 dB |
| Radeon 8060S **integrated GPU**, RDNA3.5 HIP mode 4/0 | **509.77** | **456.83** | 34.129865 dB |
| RX 6900 XT same mode 4/0 as 8060S | 841.99 | 681.38 | 34.129865 dB |

AMD results are paired fixed-camera four-pass means (1352×1014, 300 timestamps, first 11 frames discarded per pass). GPU event spans and synchronized event-wall are separate measurements; original paper FPS is not the same instrumentation. The device-specific modes use identical numerical weights and exact RGB/key parity against each local baseline; CPU, ROCm version and GPU differ, so this is not a controlled GPU-only experiment. RX mode 4/1 and mode 4/0 separate standalone legacy protocol runs were 817.05/651.15 and 851.30/690.96 GPU/event-wall FPS respectively; 8060S mode 4/0 standalone 487.52/433.29. Runtime drift is disclosed rather than treating paired and standalone results as additive. The source footage and model files remain local and are not redistributed.

[RX official checkpoint analysis](README_STAGE18_OFFICIAL_RDNA2.md) · [RX aggregate](reports/stage18_official_sear_rdna2.json) · [8060S aggregate](reports/stage18_official_sear_strixhalo.json).

## Historical Stage 14: upstream-informed HIP training and synchronized inference (2026-12-28 JST)

We reviewed the new Apache-2.0 Flash4DGS source at [f7fb06749a4bed65e61614422fa6e565e253f08f](https://github.com/BinCVER/Flash4DGS/tree/f7fb06749a4bed65e61614422fa6e565e253f08f), and independently implemented 300k first-timestamp calibrated MVS / spatial KNN initialization, FP32 fused loss and Adam, checkpoint-state continuity, and wave32 pair reservation / guarded padded sort. No author code or weights are distributed. The independent model and published numeric CPS interoperability experiments remain distinct.

| Full-resolution Sear Steak independent training, 7,000 updates | Stage 13 fresh | Stage 14 D |
|---|---:|---:|
| Wall time | 46m 21s | 33m 57s (−26.76%) |
| Final Gaussians | 754,500 | 439,472 |
| Held-out cam00 PSNR | 31.0762 dB | 30.9136 dB |
| GPU stream FPS (existing indexed renderer) | 569.83 | 653.41 |
| Synchronized E2E FPS (same evaluation protocol) | 525.80 | 596.93 |

The controlled same-input 60-update training microbenchmark was 2.27× faster (0.28738 to 0.12657 s), and the full run is 1.365× faster. The lower held-out PSNR makes Stage 14 D a throughput-oriented variant rather than a universal replacement. A separate 1,500-step gain-free refit was rejected: held-out quality did not improve (30.91338 dB, 489.01 sync FPS). The prior quality-first Stage 13 refit (32.6821 dB, 426.72 sync FPS) is retained. Neither independent model achieves the joint 34.13 dB / 500 sync FPS target.

With the very same Stage 14 D model, the new renderer improved synchronized FPS from 532.61 to 607.92 (+14.14%) at the fixed camera and from 535.70 to 558.03 (+4.17%) along a moving camera path in the release-DLL paired repeat. All 600 output frames and valid sort keys were bit-identical; fixed-camera PSNR was unchanged. GPU-event span FPS declined slightly (separate measurement), so the observed benefit is synchronized throughput, not a claim of faster pure GPU kernels. The paired repeat is distinct from the training-run timing above. The prior official CPS numbers refer to a separate, noncommercial interoperability test.

[Training and validation](README_STAGE14_TRAINING.md) · [Inference reproduction](README_STAGE14_INFERENCE.md) · [Japanese inference results](RESULTS_STAGE14_INFERENCE_JA.md) · [Training aggregate](reports/stage14_training_summary.json) · [Inference aggregate](reports/stage14_inference_summary.json) · [Rejected refit aggregate](reports/stage14_gainfree_refit_summary.json).

## Historical Stage 4: independent full-resolution pixel training (2026-12-27 JST)

Stage 4 starts from **190,000 independently initialized Gaussians**, not official CPS or Stage 3 weights, and uses the original Sear Steak training videos, 20 cameras and 300 timestamps. Images are decoded to full-aspect 1352×1014; each update uses four actual 512×512 pixel patches, not rescaled thumbnails. The run completes 7,000 updates (73.47 minutes), with 7.34B sampled pixels and 48.62% exact unique pixel coverage. This is only 19.12% of the paper's 7,000 full-image four-view update pixel budget, so the training schedules are not equivalent. The independent train-side selection chooses step 7,000; cam00 never enters training or selection. All experimental non-DC band proposals were rejected, leaving DC-only appearance.

| Sear Steak, cam00 × 300, 1352×1014 | PSNR (dB) | GPU stream FPS | Sync E2E FPS |
|---|---:|---:|---:|
| Original paper (RTX 4090) | 34.17 | 1,930 (reported) | not reported |
| Same official CPS, independent HIP renderer | 34.130 | 504.48 | 472.04 |
| **Stage 4, independently trained** | **30.880** | **696.99** | **640.33** |

The Stage 4 render uses the corrected sentinel and conservative 128-bin temporal index; pixel parity versus the corrected unindexed reference is exact across all 300 frames. P95 GPU stream latency is 1.565 ms; sync E2E 1.742 ms. The independently trained model is 3.25 dB below our official weight rendering benchmark while 38.2% faster on the same hardware. The smaller/less expressive model makes this a **quality–throughput tradeoff**, not a claim of performance superiority at matched quality. See [Stage 4 reproduction](README_STAGE4.md), [Japanese report](RESULTS_STAGE4_JA.md), and [aggregate measurements](reports/evidence/stage4/).

## Official numeric CPS interoperability (2026-12-27 JST)

We separately evaluated the authors' published numeric CPS checkpoints for Coffee Martini and Sear Steak using our independent rectangular HIP renderer, without loading executable pickle files or distributing checkpoints. Full 1352×1014, held-out cam00 × 300 frames, four timed passes excluding the first 11 frames of each.

| Scene | RTX 4090 paper PSNR / FPS | RDNA3.5 PSNR | GPU stream FPS | Sync E2E FPS |
|---|---:|---:|---:|---:|
| Coffee Martini | 28.84 / 1,671 | 28.759 | 413.93 | 390.62 |
| Sear Steak | 34.17 / 1,930 | 34.130 | 504.48 | 472.04 |

The corrected sentinel single-predicate tile emission removes a rare historical two-pass count/emit overwrite. Conservative temporal indexing (128 bins) is bit-identical to the corrected reference on all 300 held-out frames per scene. FPS includes projection, sort and rasterization; no file I/O/display/preparation. These are official-weight interoperability tests, **not independent training results**. The paper's 32.34 dB/1,841 FPS refers to six-scene means. See [CPS setup](README_OFFICIAL_CPS.md), [results (JP)](RESULTS_OFFICIAL_CPS_JA.md) and [aggregate data](reports/evidence/official_cps/summary.json).

## Historical Stage 3 / ROCm SDK 10.2 (2026-12-27 JST)

Stage 3 was trained on the same noncommercial Sear Steak sequence and fixed camera split, at 224×224. Training-only importance pruning reduced 24,576 to 14,336 Gaussians; held-out cam00 PSNR increased from Stage 2's 20.37 dB to 22.17 dB at the same 224×224 audit resolution. See [Stage 3 training protocol](RESULTS_STAGE3.md).

The system Python environment was then upgraded using the [official AMD PyTorch wheels](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?rocm-ver=10.2.0): ROCm SDK **10.2.0**, PyTorch **2.15.0+rocm10.2.0**, ROCm device-gfx1151, torchvision 0.29.2 and torchaudio 2.11.1. The HIP component reports **7.17.26434**, which is distinct from the encompassing SDK version. Previous 7.14/7.15 packages were removed from the active Python environment; all retained renderer variants were rebuilt with the new compiler.

| Same Stage 3 checkpoint / 1014² | Central FPS | Full timeline FPS |
|---|---:|---:|
| Before (SDK 7.14, α1e-5) | 506.54 | 564.57 |
| Immediately after SDK 10.2 (α1e-5) | 532.37 | 586.36 |
| Before (SDK 7.14, α1e-4) | 688.59 | 783.98 |
| Immediately after SDK 10.2 (α1e-4) | 652.50 | 749.05 |
| SDK 10.2, wave32 B64 dynamic | 685.42 | 789.27 |
| SDK 10.2, wave32 B64 + whole-frame HIP Graph | **705.41** | **809.58** |

All rows above pass the renderer parity gate; the same checkpoint's 224-square held-out PSNR was 22.173479 dB before and after. The last configuration records steady-state graph replay for prescribed timestamps, immutable geometry and fixed evaluated camera. Capturing 40 graphs took 1.33 s, excluded from steady-state timing; interactive unseen times use dynamic rendering and camera/model changes invalidate graph caches. We do not claim identical performance for arbitrary camera movement or production-scale scenes. The new ROCm baseline had a 5.24% loss in the fastest accepted old central configuration; the later optimization recovered it, with +2.44% central and +3.27% full-interval FPS compared with the old best.

[Detailed before/after report (JP)](RESULTS_ROCM10_2_JA.md) and [raw numerical benchmark records](reports/evidence/stage3/). Historical Stage 1 and 2 results below are retained unchanged. To reproduce the new graph/mode tests after following the Stage 3 training recipe, rebuild using the official SDK, then run:

```powershell
New-Item -ItemType Directory -Force rocm_upgrade_10_2
.\build.ps1
python -u stage3_evaluate.py stage3_pruned_14336_cost6
python -u stage3_mode_tuning_10.py
python -u stage3_graph_10.py
python -u stage3_graph_tuned_10.py
```

## Historical Stage 2 headline measurements

Historical Stage 2 measurements were collected on MS-S1 Max, Radeon 8060S (gfx1151, wave32), Windows 11, HIP/ROCm 7.14 and PyTorch 2.13.0a0 ROCm. FPS includes projection, pair counting/emission, sorting and rasterization; no display presentation or file I/O. Compare only within each unchanged scene and renderer workload. Three batch median; see the numerical records in [reports/evidence](reports/evidence/).

| Workload | v5 | v8 | alpha 1e-5 | alpha 5e-5 |
|---|---:|---:|---:|---:|
| Synthetic stress: 600,000 points, 1352 × 1014 | 214.9 | 245.5 | 487.0 | **525.9** |
| Sear Steak full 10 s pilot: 12,288 points, 1014 × 1014 rendering | 250.3 | 315.5 | **517.5** | **599.2** |

The 600k workload is synthetic and **not a trained Sear Steak model**. The real-scene pilot uses all 21 cameras (20 training, cam00 held completely out), 300 source frames sampled every 5 frames, **112 × 112 center-cropped training**, 60 held-out observations, mean reconstruction PSNR **20.84 dB**. It is a coarse model, not high-resolution paper-quality reconstruction. The full-sequence training was run for 1200 steps; the model retained the best training-side checkpoint at step 200 because later training was less stable. The previously measured 6,144-point, ~2 s pilot achieved 21.34 dB and 1,140.6 FPS at 1014 × 1014; that smaller pilot is not equivalent to the 10 s workload.

### Throughput progression (identical synthetic stress workload)

| Kernel | FPS | Change |
|---|---:|---|
| v2 | 39.8 | baseline |
| v3 | 101.8 | temporal culling, polynomial SH |
| v4 | 161.1 | packed radix keys |
| v5 | 214.9 | 32×32 tiles, four pixels per thread |
| v6 | rejected | incorrect partial-sort order |
| v6a | ~218 | full sort, ellipse test, wave32 |
| v7 | 239.3 | wave-local microtile compaction |
| v8 | 245.5 | correct OneSweep configuration |
| alpha 1e-6 | 422.2 | conservative support reduction |
| alpha 1e-5 | 487.0 | support reduction |
| alpha 5e-5 | **525.9** | support reduction, passed quality gate |
| alpha 1e-4 / 3e-4 | rejected | failed quality gate |

### RDNA 3.5-specific optimizations and lessons

1. **Temporal visibility / sparse appearance:** skip low-contribution temporal support; evaluate only active SH coefficient prefixes using polynomial basis terms. Keep depth order and front-to-back compositing.
2. **Packed tile/depth/id keys:** compact 64-bit keys, eliminate separate index gather and use rocPRIM radix sorting. Key packing reserves up to 2^20 primitives and 8192 tiles; current pair budget is 32M. Never assume partial sorting is correct without verifying sorted ordering and output parity.
3. **32×32 tiles and wave32 microtiles:** each thread evaluates four neighboring pixels; an 8×16 pixel wave-level region improves coherence. Use ballot-based lists to skip Gaussians that do not intersect the microtile, keeping original order. Workgroup LDS structure-of-arrays reduces shared traffic and keeps hot coefficients contiguous.
4. **Ellipse intersection and incremental math:** use the quadratic ellipse-versus-tile intersection instead of only an axis-aligned rectangle; use incremental q evaluation across adjacent pixels and fast exponential/early termination options. These reduce work but alone do not guarantee a large gain.
5. **rocPRIM OneSweep:** the default partial radix path was incorrect for the packed representation in the test (v6, max RGB error ~0.5). v6a restored full sort; v8 selected the OneSweep route with merge threshold=0, reducing sort overhead while passing parity.
6. **Opacity-adaptive support (approximate):** use an effective quadratic cutoff q_max = clamp(-2 log(alpha_cut / peak_alpha), 0, 40). Skip temporally faint Gaussians and shrink ellipse support before tile emission and wave lists. The largest accepted tested threshold was 5e-5. This reduces tile pairs and raster workload; it is **not mathematically identical**. On the 600k stress workload, max RGB difference vs v5 was 0.001728, RMSE 5.56e-5; on the full Sear Steak pilot, max difference 0.000208, RMSE 1.11e-5. 1e-5 is a more conservative option and still exceeded 500 FPS on the real-scene pilot.
7. **Quality gate before speed claims:** same inputs, reference v5, max absolute RGB difference < 0.5/255 and RMSE < 1e-4; reject failed variants regardless of speed. This is renderer parity, not ground-truth reconstruction PSNR. Use v8 or separately validated thresholds on new scenes. For the smallest rendered images, v5 may be faster due to overhead.
8. **UMA and XDNA2:** measured copy bandwidth ~210 GB/s, reference theoretical LPDDR5X-8000 256 GB/s. The paper's RTX 4090 result is not directly comparable: different hardware, trained model and workload. Estimate 273 GB/s only as a sensitivity case, not the measured system speed. Fixed INT8 descriptors were verified on real VitisAI EP NPU nodes concurrently with GPU work, but the tested small batch was slower than CPU and contention increased training time ~9.8%. Input-frame pruning degraded image quality in the test; disabled by default. Use NPU for independent, sufficiently large preprocessing batches, not as a presumed acceleration of irregular rasterization/backpropagation.

Detailed results, including rejected branches: [Stage 1 (JP)](RESULTS_JA.md), [Stage 2 (JP)](RESULTS_STAGE2_JA.md).

## Build and reproduce

### Prerequisites

Windows x64, gfx1151-compatible HIP toolchain including rocPRIM, Python with a ROCm-enabled PyTorch build, NumPy, Pillow and SciPy. Use separate Ryzen AI 1.8 environment with ONNX and ONNX Runtime VitisAI EP for optional NPU experiments. OpenCV and FFmpeg are required only for Sear Steak dataset preparation / preview. No vendor driver is installed or system BIOS/power settings changed by these commands.

From the repository in PowerShell:

```powershell
# Compile all HIP variants with the installed HIP compiler; creates local DLLs.
.\build.ps1
python numerical_regression.py
python reconstruct.py --res 96 --points 384 --steps 600 --geom-lr .003 --color-lr .006 --radius .015 --grow-start 60 --grow-every 20 --compare --uniform-progressive --name tuned_full
python stress_rdna.py --counts 10000 100000 600000 --frames 6
python packed_rdna.py
python multitile_test.py
python profile_rdna.py
python alpha_test.py
```

Run benchmarks in isolation (no concurrent training). Build output, footage, models, generated frames and caches are ignored. See [Stage 2 run instructions](README_STAGE2.md) for the individual commands and the full 21-camera training recipe.

### Original-paper dataset: noncommercial research only

The Sear Steak sequence is from [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video), used in dynamic 4DGS evaluation. The distribution is licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Obtain the original `sear_steak.zip` directly from the [official release](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0), review its terms, verify the archive and extract locally into `research_data_neu3d/sear_steak/`. This repo contains **no noncommercial source footage, calibration files, converted frames, derived checkpoints, or rendered video**. Published material consists of independent source, instructions and aggregate metrics. The dataset evaluation is for noncommercial research, not a commercial product demonstration.

```powershell
python -m pip install --no-deps --target vendor_cv opencv-python-headless
python prepare_neu3d.py --res 112 --frames 300 --stride 5 --max-cam 20 --name sear_steak_full
python dense_neu3d_init.py --name sear_steak_full --anchors 7 --grid 36 --cams 5
python reconstruct.py --dataset research_data_neu3d/sear_steak_full/views_dense.npz --res 112 --points 12288 --steps 1200 --geom-lr .00008 --color-lr .001 --grow-start 900 --grow-every 150 --radius .004 --name neu3d_sear_steak_full --sparse --sparse-chunk 8 --use-init-sigma --opacity-init 1.3 --temporal-sigma .24 --freeze-geometry 100 --keep-best --clamp-dc --cover-all-views
python benchmark_real.py neu3d_sear_steak_full sear_steak_full
python render_neu3d_local.py neu3d_sear_steak_full sear_steak_full
python make_neu3d_local_video.py neu3d_sear_steak_full sear_steak_full
```

The independent pipeline uses LLFF pose conversion, SIFT triangulation, depth-completed training-image initialization, time-indexed Gaussians, tiled differentiable rasterization, and an explicit hold-out. The independent training path does not fetch author code or initialize from author checkpoints. The optional CPS interoperability benchmark is separate. The independent NPZ format is not a standard PLY/CPS interchange format.

## Roadmap

- Further high-resolution and full-aspect-ratio reconstruction; improved geometric stability and high-density adaptive growth beyond the Stage 3 pruning experiment.
- GPU tile-local backward accumulation; profile register pressure, LDS, occupancy, bandwidth and sorting.
- Exact matched model/quality/workload comparison on RTX 4090, and AMD discrete GPUs, rather than extrapolated FPS.
- Keep source footage and derived artifacts local; use separately rights-cleared SceneHarbour footage for commercial evaluation.
- Continue measuring quality, temporal consistency, throughput and memory with the same split and baseline.

## References and provenance

- Huang, Guoxi et al., **[Flash4DGS: Fast and Compact 4D Gaussian Splatting for Dynamic Scene Rendering](https://arxiv.org/abs/2612.30011v1)**, 2026. [Authors' official implementation and weights](https://github.com/BinCVER/Flash4DGS) (reference link only; not used), [their license](https://github.com/BinCVER/Flash4DGS/blob/main/LICENSE.md).
- Wu, Guanjun et al., **[4D Gaussian Splatting for Real-Time Dynamic Scene Rendering](https://guanjunwu.github.io/4dgs/)**, CVPR 2024. [Official code](https://github.com/hustvl/4DGaussians), reference link only.
- [Neural 3D Video Synthesis](https://github.com/facebookresearch/Neural_3D_Video), CVPR 2022.
- [AMD Ryzen AI Max+ 395](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html), [rocPRIM](https://rocm.docs.amd.com/projects/rocPRIM/en/latest/), [Ryzen AI NPU deployment](https://ryzenai.docs.amd.com/en/1.8/modelrun.html).
- [NVIDIA Ada architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf).

The Git history was reconstructed from the original and Stage 2 source archives in logical implementation order because no prior Git repository existed. Original archive snapshots were not available for every intermediate edit; commits are reconstructed milestones, not backdated original commits. Numeric evidence copies omit local paths and hardware identifiers. See [NOTICE](NOTICE.md) for publication and rights boundaries.

## 日本語概要

SceneHarbourの試験プロジェクトとして、Flash4DGS論文の数式を参考にAMD Strix Halo向け独立実装を公開します。法的な意味でのクリーンルーム実装ではありません。論文の著者実装・学習済みモデルは使用していません。合成60万点・1352×1014で525.9fps、非商用データセットSear Steakの粗い12,288点モデルを1014×1014で描画して599.2fpsを実測しました（112×112学習、未学習cam00でPSNR20.84dB）。論文と同等の品質・条件の結果ではありません。高解像度・高密度化と学習安定化を継続します。元データや派生モデルは一切配布せず、研究コード・再現手順・集計測定結果のみ公開します。


## Stage 5: full-resolution independent refinement

Sear Steak 1352×1014, all 300 held-out frames: 32.4392 dB / 364.41 GPU FPS / 343.68 synchronous E2E FPS. Stage 4 improved by 1.5590 dB; 1.6907 dB remains to the independently rendered official checkpoint, with a throughput regression. See [Stage 5 reproducibility](README_STAGE5.md), [Japanese results](RESULTS_STAGE5_JA.md), and [aggregate evidence](reports/evidence/stage5/). No noncommercial data or derived models are distributed.


## Stage 6: independent fine-tuning

Sear Steak native 1352×1014, 300 held-out frames: 32.6011 dB / 365.45 GPU FPS / 343.61 E2E FPS. The original Stage 4 quality gap is reduced by 52.96%, with 1.5288 dB remaining and lower throughput than the official-checkpoint benchmark. See [Stage 6 reproduction](README_STAGE6.md), [Japanese results](RESULTS_STAGE6_JA.md), [safe aggregate metrics](reports/evidence/stage6/).


## Stage 7: independent spatiotemporal densification

Sear Steak 1352×1014, 300 held-out frames: 32.6836 dB / 324.80 GPU FPS / 310.53 synchronous E2E FPS. Stage 4 quality gap reduced by 55.5%, remaining 1.4462 dB; marginal quality gain with throughput regression. See [Stage 7 recipe](README_STAGE7.md), [Japanese results](RESULTS_STAGE7_JA.md), [aggregate evidence](reports/evidence/stage7/).


## Stages 8–9: generalization and compaction

Coverage/MSE refinement improves internal validation but regresses cam00; 32.5006 dB / 320.69 GPU FPS / 304.25 E2E FPS. None of the tested compactions or alternative render modes met both train-side quality and repeatable throughput gates. See [reproduction](README_STAGE8_9.md), [Japanese results](RESULTS_STAGE8_9_JA.md), [Stage 8](reports/evidence/stage8/), [Stage 9](reports/evidence/stage9/).


## Stage 10: camera-coherent angular SH cache

No retraining. Fixed-position cam00 GPU FPS: Stage 6 402.91 (32.6011 dB), Stage 7 361.22 (32.6836 dB), Stage 8 354.54 (32.5006 dB). Same-session gains +17.3–27.4%, FP32 parity over all 300 frames. Cache rebuild every frame reduces moving-view throughput; not a general interactive speedup. The joint 34.13 dB / 500 FPS goal remains unmet. [Reproduction](README_STAGE10.md), [JP results](RESULTS_STAGE10_JA.md), [safe aggregate](reports/evidence/stage10/).

## Stage 11: common-camera model diagnostics and contribution-based compaction

Stage 7 has 2.09x time-active points and 2.20x sort candidates despite fewer total points than the official numeric checkpoint. 5% independent Stage 6 pruning improves train-camera GPU speed by 3.1% but misses the 4% gate; other candidates miss quality. No refit/held-out selection occurred. A synthetic alpha-gradient audit identifies and corrects a high-opacity clamp error; trained-model impact is not established. [Reproduction](README_STAGE11.md), [JP report](RESULTS_STAGE11_JA.md), [aggregate evidence](reports/evidence/stage11/).

## Stage 12: adaptive SH and static surface refinement

Final train-camera model: 340k→320k points, mean total SH rows 29.52→8.10, GPU FPS 380.43→477.05 (+25.4%), train validation PSNR 31.7786→31.6975 dB. The quality gate rejected the candidate; no new cam00 evaluation. Previous checkpoints are preserved. [Reproduction](README_STAGE12.md), [JP report](RESULTS_STAGE12_JA.md), [aggregate metrics](reports/evidence/stage12/).

## Stage 13: native differentiable HIP full-view training
[Implementation, reproduction and limitations](README_STAGE13.md) | [Japanese results](RESULTS_STAGE13_JA.md) | [Aggregate evidence](reports/evidence/stage13/). Independent 7000-step training and two 2000-step refinements: 569.83 GPU FPS at 31.0762 dB, and 452.62 GPU FPS at 32.6821 dB on native Sear Steak 1352×1014. The joint 34.13 dB / 500 GPU FPS goal is not yet met.

## Stage20: Vulkan inference
Native Vulkan compute backend on MS-S1 Max, 300-frame official Sear Steak CPS quality gate and fresh ROCm 10.4 comparison. [Implementation, benchmark, and reproduction](README_STAGE20_VULKAN.md).

## Stage21: large-splat Vulkan, wave32/FMA and Zen5 SIMD
Exact original CPS, 300 fixed + 300 moving quality gates, 4-pass HIP 10.4 vs Vulkan speed comparison. [Results, ISA evidence and reproduction](README_STAGE21_VULKAN.md).
