# Stage19: standalone native C++/HIP inference and RDNA3.5 WMMA experiments

## Scope and input identity

This is inference-only on the original author's **Sear Steak** numeric CPS export, not SceneHarbour's independent training checkpoint. Target: AMD Ryzen AI Max+ 395 / Radeon 8060S gfx1151, MS-S1 Max, Windows, existing ROCm SDK 10.2 / HIP 7.17 and original Stage18 code. No existing model, thresholds, angular coefficient bands or renderer defaults changed; independent source implementation only.

Author checkpoint URL: [laputazz/Flash4DGS iteration_7000](https://huggingface.co/laputazz/Flash4DGS/resolve/main/n3dv/sear_steak/point_cloud/iteration_7000/cps_export.npz). Input hashes:

- CPS NPZ: 99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077 (48,995,166 bytes).
- Cameras JSON: 8e4c31672af8e3e884f3d45ee1c0b057083eb3ff6324c3d79e1a3826b275b052.
- Local held-out decoded cam00 RGB NPY: 1e46dea84611e169ea4a1eabc02c1bb3d4188e628eb624366ea8fffedc03fd27.
- Normalized contiguous G FP32[450886,18]: b60bba0ab4d7c1727df8610fd9bafe1798714559fb9323b3855d91eddf774643
- C FP32[1490111,3]: 03b9e997b08d5d5971e9a4bcc29ec3a73a156f53265f941e849e154cf2f752bf
- O int32[450887]: 68fcebb432a58362c833dc7a685ce0a5697ecbb818fbbe9a9c5548aa514f3501

All normalized buffers are byte-identical to prior NumPy/Torch/Python CPS normalization. Native reader supports the known author's ZIP_STORED NPZ (all 11 entries uncompressed), verifies whole file SHA256 and member CRC32, validates shapes/dtypes/size, packs SH prefixes and computes official-format quaternion transforms and conditional covariance in C++ FP64. It deliberately rejects compressed/unknown checkpoint variants rather than claiming a generic NPZ implementation. Camera JSON read and fixed pose checked in C++, no preprocessing conversion. Native Windows CNG streams SHA for the local heldout NPY. No Python, Torch, ctypes, downloaded code execution, or pickle in the executable.

## Build and run

Keep the original rights-authorized NPZ/camera/GT files in a private local directory, following README_OFFICIAL_CPS. Data, models, decoded images and videos remain excluded from version control. The Neural 3D Video data is CC BY-NC 4.0; follow the author's checkpoint's separate terms.

```powershell
./build_stage19_native.ps1
# data = folder containing cps_export.npz, cameras.json, cam00_rgb_1352x1014.npy
./outputs/stage19_native/stage19_native.exe $data outputs/stage19_native/native_initial.json
./outputs/stage19_native/stage19_native.exe $data outputs/stage19_native/native_repeat.json --timing-only
./outputs/stage19_native/stage19_native.exe $data outputs/stage19_native/native_final_quality.json --quality-only
./outputs/stage19_native/stage19_native.exe $data outputs/stage19_native/wmma_gate.json --wmma-gate
./outputs/stage19_native/stage19_native.exe $data outputs/stage19_native/padded_gate.json --padded-gate
```

Train-only optional gates require local train RGB NPYs for cameras 01,08,15 in the sibling research_data_neu3d/sear_steak_stage4_fullres/ directory. Those modes are diagnostic only and are never chosen by the default executable path. Build script also generates device assembly in ignored output. Separate `stage19_python_compare.py` is a comparator only; run it in the existing private research checkout (matching source/DLLs) with its local PYTHONPATH and result path. It is not required or invoked by C++.

## Native pipeline and quality

CPU C++ constructs all 128 exact temporal candidate lists once and uploads packed indices and model buffers. Per frame, C++ selects the appropriate temporal bin, launches original HIP project/count, rocPRIM prefix inclusive scan, count readback, exact tile emission, stable reduced-bit sort (mode4) and full-resolution FP32 16×16 composition. Device allocations persist and expand only on overflow; ordinary timed frames have no model upload, camera upload, GT image, output readback or allocation. C++ host controls full render/synchronization and uses std::chrono::steady_clock plus HIP events. Quality is C++ readback plus RGB-float MSE accumulated in FP64; different reduction order from Torch explains the tiny final PSNR difference.

- All 300 official fixed cam00 timestamps: C++ mode0 (64-bit radix) vs mode4 (stable [20,64) bits) RGB and full valid packed keys **bit-identical**, maximum delta/RMSE 0.
- Synthetic 257 equal-depth points repeated three times and forced capacity growth: exact key tie order and RGB.
- Native RGB-float PSNR **34.12986255 dB**, RGB8 rounded **34.11520020 dB**; corresponding Python 34.12986499/34.11519924. No quality drift beyond numerical reduction convention.
- Separate C++/Python fresh run comparisons: frames 0,150,299 raw FP32 RGB and valid-key SHA256 each match exactly. Full 300 parity within native renderer and prior Python exact full-reference gate; cross-language hashes are sampled, not a claim that every frame was rehashed cross-language.

## Timing: same protocol, separate sessions

Resolution 1352×1014, 300 frames at i/299; 4 passes ×289 after first11 discarded, 1 second warm-up per paired arm, alternating arm order each pass. Plain synchronized wall duration around render + HIP completion (closest to author wall benchmark) is distinct from GPU-stream event interval and event-wall wall duration; event intervals include any host-count stall. No timing of asset prep, decode, display or output transfer.
| Session / renderer | Plain sync FPS | GPU stream FPS | Event-wall sync FPS |
|---|---:|---:|---:|
| Native first, full-key mode0 |466.199|475.843|432.493|
| Native first, stable mode4 |478.008|505.415|458.709|
| Python fresh, indexed base |465.547|492.850|457.002|
| Python fresh, Stage18 mode4 |477.456|522.012|467.492|
| Native repeat, full-key mode0 |484.515|555.975|491.049|
| Native repeat, stable mode4 |518.803|550.695|503.593|

The initial C++ plain sync and Python plain sync are essentially equal. Native repeat achieved >500 plain/event-wall FPS, but substantial run-to-run clock/runtime variability means 500 is not yet a guaranteed sustained minimum in all sessions. The repeat's mode4 event GPU is slightly below mode0; do not call it a pure GPU gain. Event-wall minus GPU interval for mode4 ~0.201ms native first, ~0.170ms native repeat, ~0.223ms Python fresh; indicative full host/event/driver/sync overhead, not isolated Python execution or CPU IPC. Eliminating the Python runtime makes deployment native, without claiming a robust large C++-only throughput gain. Author reported 3,809 FPS on RTX4090 in updated upstream [benchmark code](https://github.com/BinCVER/Flash4DGS/blob/2e8404a71f305029bb67240d541107ef3fcdf8d4/scripts/benchmark_fps.py); that updated paper/model identity and hardware/software environments are not established as identical to this original downloaded numeric checkpoint. GPU event FPS is not the same as author synchronized wall benchmark.

## Actual WMMA and bounded alternatives

Uses installed ROCm rocWMMA matrix-core API, [AMD rocWMMA docs](https://rocm.docs.amd.com/projects/rocWMMA/en/latest/index.html). 16×16×16 FP16 input with FP32 accumulation; four block-diagonal camera rotations grouped into 64 projected positions/wave. Mode5 uses actual FP16 matrix transform for position, mode6 adds three WMMA products for FP16 high/low residual compensation, mode7 uses WMMA depth only for conservative definitely-behind-near-plane rejection followed by original exact FP32 projection for other candidates. Approximate transform changes depths and therefore packed keys; even high PSNR is not sufficient to accept.

Device compiler assembly for the integrated kernels (generated by build script, not fabricated labels):

```
stage19_wmma_project<5>:
  v_wmma_f32_16x16x16_f16 v[20:27], v[9:16], v[1:8], v[20:27]
stage19_wmma_project<6>:
  v_wmma_f32_16x16x16_f16 v[43:50], v[27:34], v[9:16], v[43:50]
  v_wmma_f32_16x16x16_f16 v[43:50], v[35:42], v[9:16], v[43:50]
  v_wmma_f32_16x16x16_f16 v[43:50], v[27:34], v[1:8], v[43:50]
stage19_wmma_project<7>:
  v_wmma_f32_16x16x16_f16 v[20:27], v[9:16], v[1:8], v[20:27]
```

Actual instruction count per integration template 1/3/1. A separate initial identity matrix diagnostic showed max absolute output error 2.38e−7, demonstrating why FP32 accumulator does not guarantee bit-exactness.
All variants evaluated on 3 training cameras ×12 timestamps (no held-out GT accessed for selection), and synthetic same-depth plus near-plane cases/forced overflow. Plain synchronization in short alternating A/B is diagnostic, not the fixed official 4-pass result.

| Mode | Train PSNR (base → candidate) | Maximum RGB diff | Key mismatch frames | Plain sync FPS base → candidate | Decision |
|---|---:|---:|---:|---:|---|
| 5 FP16 WMMA |33.272546 →33.277463|0.264326|36/36|514.353→516.046|reject parity|
| 6 corrected WMMA |33.272546 →33.272553|0.029372|36/36|520.230→519.758|reject parity|
| 7 conservative WMMA guard |33.272546→33.272546|0|0/36|521.379→521.288|exact, no gain|
| 8 adaptive padded host dispatch (not WMMA) |33.272546→33.272546|0|0/36|523.987→513.572|exact, slower|

Mode5 synthetic also differs; mode6 synthetic key count exact but RGB max8.64e−7. Mode7 and mode8 synthetic/full-key/RGB exact; mode8 suppresses mid-frame CPU count sync with bounded padded stable sort, overflow rendering discarded and retried, but extra sorting/sentinel work makes it slower. No optional mode meets the preregistered strict exact parity + >1% short sync speed requirement, so no extra holdout selection or relaxed gate. Mode4 remains the default. WMMA has low useful arithmetic density for tiny per-point 3×3 geometry transforms and requires packing/storing/possibly recomputing projection; other rendering phases dominate. These tests do not support a WMMA acceleration claim.

Sanitized aggregate only: stage19_native_summary.json. Full local ignored logs in outputs/stage19_native/. No dataset, checkpoint, calibration, generated video, raw images, EXE or DLL distributed.
