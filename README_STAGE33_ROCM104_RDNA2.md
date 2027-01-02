# Stage33 — RX 6900 XT native HIP10.4 retest (2027-01-02 JST)

Actual AMD Radeon RX 6900 XT gfx1030 (2020 GPU, 16GB), Ryzen Threadripper 3990X, unchanged Windows driver 32.0.21045.35002. After the earlier user-authorized reboot, all Stage33 tests completed with **zero new GPU WER/TDR events**, PnP OK. No reboot, driver change, registry change, system Python/pip change, unrelated app termination or replacement of the proven HIP10.0 installation. The prior Stage32 Vulkan measurements and quality caveats are unchanged.

## Official distribution and isolation

[TheRock supported GPU development status](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md) lists Windows gfx1030 as build, sanity and validation passing; this is nightly-development readiness, not a blanket released SKU certification. [TheRock release documentation](https://github.com/ROCm/TheRock/blob/main/RELEASES.md) describes the official [AMD nightly index](https://nightly.repo.amd.com/rocm/whl-next/) and Python venv install of ROCm with device-specific extras. Latest coherent Windows complete set at decision time was `10.4.0a20270101` (1/02 metadata exists, but corresponding Windows core/devel/device wheels were not listed yet). Install exact matching `rocm`, `rocm-sdk-core`, `rocm-sdk-devel`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx1030`; same version PyTorch 2.13.0+rocm10.4.0a20270101 and dedicated gfx1030 PyTorch device wheel for separate private training pilot. `rocm-sdk init` completed inside isolated venv; no target override or cross-architecture file use.

All seven downloaded artifacts total 1,913,632,720 bytes and matched official TLS-origin HEAD Content-Length and published S3 ETag, including multipart ETag reconstructed from 8MiB chunks. Local SHA-256 recorded for each artifact. Internal wheel RECORD checks (24,394 entries in six wheels, and 17 additional entries in rocm-bootstrap) passed SHA-256 and size; no path traversal. Some AMD wheel RECORD digests use hexadecimal rather than base64; both were decoded correctly. The index did not publish a separate signed SHA-256 value and the HEAD responses had no SHA-256 header; local hashes are not claimed as vendor signatures. `pip check` in isolated venv reports no broken requirements. Published manifest in JSON contains only public artifact URLs, static file identity hashes and aggregate verification, not private system paths or files.

SDK 10.4.0a20270101; HIP 7.19.26523, AMD clang24.0.0git `86b48cefb21df54e581ca33bf2cc45239094a844`, runtime DLL file version 10.0.3690.0. Note distinction between SDK package version and Windows DLL file version. Actual loaded runtime was `amdhip64_7.dll` SHA256 `165c56bb61662d533b9ef23efd412b2a083e3862c7ed598c380f6c0f3ba5c266`, app-local module exact identity enforced and recorded in each C++ report, runtime numeric71926523. Probe gfx1030, available total graphics bytes17,163,091,968. True single-frame render successful. No HIP10.4 driver compatibility bypass needed.

## Matched runtime/compiler experiment

Keep the exact same original official Sear and Coffee models, 1352x1014, fixed and moving trajectories, 300 timestamps each. Same normalized G/C/O hashes and camera path hashes. For quality run old binary as named pipe RGB reference; the candidate C++ reads, compares and validates each frame. Fixed PSNR additionally against the exact original GT hash. Moving PSNR is not claimed. Five passes ×289 measured per timer (11 discarded, 1-second warmup); separate GPU stream event versus plain synchronized wall. No setup/GT/pipe/readback included in timings. New 10.4 binary is recompiled gfx1030 with same `-O3`, WMMA excluded; no device arithmetic/source changes other than new host verification and diagnostics.

Also test the EXACT original HIP10.0 executable (SHA `42f8a075aaabef0a9474f3103d3e88468cc01d0598637c80d71bc2f009096fdc`) in a separate sandbox, same code object and new app-local DLL. [AMD Windows deployment guidelines](https://github.com/ROCm/rocm-install-on-windows/blob/develop/docs/conceptual/deployment-guidelines.rst) describe backward-compatible dynamic HIP runtime policy within the major version; the new runtime exports all 26 imported HIP symbols. Static ABI symbol verification alone is not a guarantee, so probe and true one-frame passed before full test, and module path/version verified in the actual process. Runtime-only A/B used identical EXE hash and alternated condition order across matched scenes/paths (both five passes). The compiled new binary was measured before the same-session old-executable A/B; compiler+runtime comparisons therefore still have sequential measurement variation. Do not conflate them with pure runtime effect.

| Scene / path | Same EXE 10.0 GPU / sync FPS | Same EXE 10.4 GPU / sync FPS | Recompiled 10.4 GPU / sync FPS |
|---|---:|---:|---:|
| Sear fixed | 879.048 / 751.899 | 884.066 / 743.628 | **905.382 / 761.735** |
| Sear moving | 699.732 / 678.687 | 702.210 / 680.672 | **713.376 / 688.136** |
| Coffee fixed | 831.490 / 671.275 | 835.053 / 677.085 | **861.229 / 689.678** |
| Coffee moving | 648.575 / 633.014 | 646.999 / 627.845 | **659.895 / 642.740** |

Pure runtime A/B GPU effect spans −0.24% to +0.57%, synchronized −1.10% to +0.87%; no decisive speed gain by DLL alone. Full SDK recompile+runtime versus same-session remeasured 10.0 baseline GPU +1.75% to +3.58%, sync +1.31% to +2.74%; versus earlier Stage32 stable fixed Sear889.086 GPU/760.291 sync, Coffee836.690/697.002, new fixed Sear +1.83%/+0.19%, Coffee +2.93%/−1.05%. Distinguish those reference sessions. Earlier Sear moving HIP10.0 timing had unstable event passes; current paired reference moving699.732 GPU is stable and is the more relevant comparison. No inflated improvement using earlier unstable 556.998 result. The accepted Stage29 Vulkan Sear fixed GPU interval remains 2728.598fps; experimental Stage30 direct was faster (2787.085 fixed, 2802.331 moving) but missed the adoption threshold. 10.4 HIP is validated moving Coffee fallback where Vulkan strict gate rejected.

All four recompiled 10.4 trajectories pass existing quality thresholds on 1200 total frames; old-exe/new-DLL comparison against the same recompiled reference also passes 1200. Sear fixed PSNR34.129862551 vs old34.129862872, Coffee28.758825805 vs old28.758825718. Mean pixel RMSE range1.2892e-7–4.5462e-7, maximum component difference≤0.0122696, much below strict0.1. Both old-runtime and same-exe new-runtime runs give the same comparison aggregates against new compiled common reference (not a direct every-pixel bit-identical proof of the old EXE runs). Per-pass timings, exact output/identity hash samples, software provenance, cold setup/first-sync timing and verified module identity in `stage33_rocm104_summary.json`.

## Reproduction

Install exact coherent SDK with official repo wheel hashes verified as above into an isolated Python312 venv; use official `rocm-sdk init`. For same-binary A/B, use separately scoped hardlinks/copies of the old EXE and VERIFIED official new runtime DLL, preserving the original app directory and system runtime. Test probe → true single-frame → quality → timing individually with post-stage WER/PnP checks. Do not start any GPU work if a new timeout appears. Do not install or change the graphics driver while testing.

```powershell
./build_stage33_hip104_rdna2.ps1 -Venv <verified-isolated-rocm10.4-venv>
# After authorization, clean device health and exact actual module SHA check:
$env:SCENEHARBOUR_GPU_EXCLUSIVE='YES'
# Probe and single-frame first (each with individual WER checks). Both compiled-new and old-exe/new-DLL must pass.
./run_stage33_rocm104_compare.ps1 -Venv <venv> -Scene both -Trajectory both
./run_stage33_rocm104_compare.ps1 -Venv <venv> -Scene both -Trajectory both -Reference newruntimeoldexe -NoTiming -OutputDirectory outputs/stage33_runtime_only_quality
./run_stage33_runtime_ab.ps1 -Venv <venv>
```

Separate private matched Stage31 6-step refit on new HIP10.4 passes strict gradient/quality and backward speed improves, but full learning wall gain fails adoption threshold; no full refit, model publication or default change. Private details are not copied here. Package wheels kept only in isolated directory as single verified reproducibility source; no dataset duplication or weights in repository. GPU released after all smoke/benchmark/training tests. No social posting.
