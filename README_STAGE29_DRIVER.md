# Radeon driver comparison: 26.11.2 vs 26.12.1

MS-S1 Max / Radeon 8060S (gfx1151). Operator confirmed installation of AMD
Adrenalin 26.12.1, WMI driver 32.0.32031.5009 (before 32.0.32029.2010).
LunarG SDK vulkaninfo identified the AMD proprietary 26.12.1 LLPC driver,
Vulkan 1.4.359, driver version 2.0.416. Original Stage25 Vulkan one-frame smoke
PSNR 34.7097 and HIP 10.4 smoke both passed. No driver restart was performed.
Chipset software was also updated during the interval, therefore any change
cannot be attributed exclusively to the display driver.

Windows Balanced power profile, 103,020,356 KiB physical RAM free before the
experiment, no competing GPU workload observed during initial counter checks.
GPU temperature/power readings were unavailable through WMI; amd-smi help did
not return and only the owned command was terminated. We cannot claim equal
temperature or power between sessions.

## Matched benchmark

Same checkpoint, 1352×1014, fixed/moving paths, pipeline and quality gate,
five passes x289 samples. 600 RGB frames per mode, same quality against HIP
10.4 as Stage28, fixed mean PSNR 34.12314581 dB vs HIP34.12986255, zero overflow.
All gates passed. The original 26.11.2 baseline used the same-session
retest in Stage28 rather than its anomalously slow first run.

| Mode/view | 26.11.2 GPU / sync FPS | 26.12.1 GPU / sync FPS | GPU/sync change |
|---|---:|---:|---:|
| Stage25 fixed | 845.255 / 731.876 | 846.531 / 748.096 | +0.151% / +2.216% |
| Stage25 moving | 849.635 / 757.946 | 847.800 / 744.678 | −0.216% / −1.751% |
| Cache 3 fixed | 861.975 / 765.705 | 859.562 / 753.457 | −0.280% / −1.600% |
| Cache 3 moving | 862.757 / 757.048 | 861.518 / 753.317 | −0.144% / −0.493% |
| Cache 5 fixed | 856.356 / 761.183 | 855.863 / 752.932 | −0.058% / −1.084% |
| Cache 5 moving | 857.897 / 767.243 | 858.113 / 749.566 | +0.025% / −2.304% |

The GPU-time difference remains below 0.3% in all six comparisons;
synchronized timing varies by up to 2.3%. No clear performance improvement
can be attributed to the driver update. Cache 3/5 remain experimental:
neither clears the predeclared 3% GPU and synchronized improvement gate.
Do not equate synchronized wall variation with GPU kernel speed.

The full quality, memory budget, pass timing and HIP reference logs appear
in stage29_driver_summary.json. Reproduce with
run_stage28_compare.ps1 -Data <official-sear-steak-directory> -OutputDirectory
outputs/stage29_driver_results. The two results directories stay separate.
