# Stage32 RX6900XT native comparator (TDR; validation blocked)

The existing Stage29/30 Vulkan renderer defaults to the Radeon 8060S. This branch adds explicit AMD RX 6900 XT selection and a gfx1030 native C++/HIP comparator with WMMA disabled. It must never silently select a different graphics adapter. A new explicit low-memory `-GeometryCache 0` mode leaves the original projection path intact; `-GeometryCache 4` continues to require all 128 temporal-bin geometry entries resident and every frame hit. Discrete VRAM / host-visible BAR behavior is checked at runtime, not assumed from Strix Halo.

RDNA2 previous Stage19 native benchmark (uncontended pooled three sessions, original Sear Steak 1352x1014): **857.81 GPU-event FPS / 696.21 plain synchronized FPS**, 34.1298628722 dB. Historical time scope and HIP runtime are recorded in README_STAGE19_NATIVE_RDNA2.md; no claim about Stage32 performance yet. The present RX uses the existing Python312 ROCm10.0 gfx1030 runtime, not the MS-S1 Max ROCm10.4 runtime. No driver update is required or performed. Complete C++ inference remains independent of Python/Torch at runtime.

## Reproduction, after explicit GPU-exclusive authorization

Data acquired from the original author's checkpoint release and dataset under their respective terms; all six expected SHA-256s are verified by `stage21_identity.hpp` and the local transfer manifest. No model, calibration, video or ground truth is distributed here. Use official Sear and Coffee checkpoint directories separately. Build with existing Vulkan SDK matching version 1.4.370.0 (glslangValidator and spirv-val). The driver features and actual target GPU are verified by the renderer. Compare both fixed and moving trajectories identically to Stage30, zero overflow, 300 frames per trajectory, all same-quality threshold gates, five passes with initial eleven discarded. Observe both GPU timestamp and full synchronization FPS; differences include CPU and driver overhead and cannot isolate Zen2 by themselves.

```powershell
./build_stage32_hip_rdna2.ps1 -PythonRoot <existing-ROCm10-Python312>
./build_stage21_vulkan.ps1 -SdkPath <SDK1.4.370.0>
$env:SCENEHARBOUR_GPU_EXCLUSIVE='YES'
./run_stage30_compare.ps1 -Data <official-checkpoint-folder> -Hip outputs/stage32_hip/stage32_hip_compare.exe -Device '6900 XT' -GeometryCache 4 -Phase pilot -Modes base,compactfusedkey
# If 4-bin geometry is not completely resident, do not treat partial fallback as Stage29.
# Run separately with GeometryCache 0 after checking the device is healthy.
./run_stage30_compare.ps1 -Data <official-checkpoint-folder> -Hip outputs/stage32_hip/stage32_hip_compare.exe -Device '6900 XT' -GeometryCache 4 -Phase full -Modes base,compactfusedkey
```

Any Vulkan device loss, HIP launch failure or unexpected capability mismatch aborts the test; no automatic restart or driver changes. Stage31 independent learning experiment remains private and is not included in this repository. The public Stage29 accepted path is unchanged.

## 2027-01-02 JST validation status: GPU trial aborted after a TDR

CPU/static build succeeded on the intended desktop: Radeon RX 6900 XT (gfx1030), driver 32.0.21045.35002, Ryzen Threadripper 3990X (64 cores, 128 threads), 128 GiB installed memory. Existing ROCm10.0 Python wheel SDK, HIP runtime file 10.0.3581.0 (amdhip64 7.15), same app-local module actually loaded. `llvm-objdump --offloading` extracts gfx1030 device bundle from the exact tested comparator (999,656 bytes); matching private training DLL also contains gfx1030. 265 Vulkan 1.3 SPIR-V modules compiled and validated; native Release and CTest budget test passed. Public Stage19/18's previously verified gfx1030 renderer kernels were unchanged from the pinned baseline before this run. No new image or timing claim follows from these build checks.

The first native HIP smoke (`--frames 1 --passes 1`) failed with `ERROR HIP: unspecified launch failure`, exit 1, no result JSON. Windows WER Application event1001 recorded LiveKernelEvent 0x141 at 14:44:17 and 14:44:45 JST, including bucket `LKD_0x141_Tdr:6_IMAGE_amdkmdag.sys`. This confirms an AMD graphics engine timeout occurrence, coincident with the smoke interval. The smoke option historically still performs warmup loops, so it is **not** a proven isolated single-frame launch. No per-API breadcrumb existed in the tested binary, so the first failing call/kernel cannot be established. The exact causal relationship between this run and prior long GPU activity is unproven. This is not a demonstrated capacity overflow, out-of-memory error, runtime mismatch, or proof of a design bug. Post-event PnP status OK, ConfigManagerErrorCode 0; approximately 77.4 GiB available physical memory and 7.45 GB dedicated GPU usage. No further Vulkan or HIP calls issued; no restart, driver installation, power/clock change, registry modification, or other workload termination.

Previously measured independent Stage18 checkpoint RX6900XT 953.19 GPU / 710.11 plain synchronized FPS / 34.027901 dB (different camera protocol) and official Stage19 857.81/696.21 FPS/34.12986 dB remain historical results; do not combine with this unsuccessful Stage32 run or claim latest Vulkan speed. Exact warm/cold comparison, geometry residency hits, and RDNA2 training parity remain unverified. Stage25 low-memory default, Stage29 accepted opt-in high-memory, and Stage30 experimental design status remain unchanged for MS-S1 Max.

### Future diagnosis, only after the user explicitly authorizes normal restart and GPU is confirmed healthy and idle

1. Preserve all other work, perform ordinary OS restart only with user approval, verify new boot time, no TDR/WER events since boot, GPU PnP/idle status. Keep same verified driver/runtime to isolate state recovery. Do not change drivers concurrently.
2. Use the new **untested-on-GPU** tracing binary, which prints before device properties, version, model normalization, memory query, model upload, buffer setup, setup sync, first draw, and warm passes; checked API failures report the numeric code, expression, phase and line. `--probe-device` returns after just property/version query, no model/allocation/kernel; stop immediately on any error or graphics timeout.
3. `--single-frame` constructs the known Sear official model, performs exactly one synchronized draw, and exits without warmup or timed repeated passes. Only after a clean probe, and only one attempt. This gives cold setup/first frame timing but not throughput or image quality.
4. If both pass, one Vulkan low-memory, no-geometry quality-only frame; no additional allocation stress. Stop on any launch/device error or new WER event. If clean then run planned 10-frame pilot and the two-scene fixed/moving full quality gates, followed by 5-pass timing. Record normalized model/renderer setup/first sync draw as distinct from steady-state draw FPS. Any high-memory setup must pass the existing cache budget and full residency checks.
5. Only when rendering is healthy may the separate private Stage31 gfx1030 learning test run. Keep current driver until these baseline tests; if persistent failure, investigate vendor-supported driver/runtime combinations and seek user approval before changing software or restarting again.

```powershell
# DO NOT run on a device in the existing TDR state.
$hip='outputs/stage32_hip/stage32_hip_compare.exe'
$data=<official-Sear-directory>
& $hip $data outputs/probe.json --probe-device
& $hip $data outputs/single_frame.json --single-frame
# Check exit and recent WER 0x141/0x117 after every individual step; do not sequence commands blindly.
```

Static post-TDR trace changes built successfully (SHA256 `42F8A075AAABEF0A9474F3103D3E88468CC01D0598637C80D71BC2F009096FDC`), do not alter device arithmetic, sorting or compositing; no GPU execution occurred after the timeout.
