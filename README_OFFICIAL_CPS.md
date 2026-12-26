# SceneHarbour — Flash4DGS official numeric CPS compatibility research

This is an independent HIP/RDNA3.5 renderer using the published mathematical equations and the official numeric CPS model format. No official implementation source files or compiled binaries are included. The public implementation was consulted only for checkpoint conventions. This is not a formal legal clean-room or commercial license assessment.

This archive intentionally does not include the noncommercial Neural 3D Video videos, camera JSONs, rendered images, CPS pretrained checkpoints, or derived checkpoints. Follow the official licenses and do not redistribute the data. The only output is numerical aggregate results.

## Tested environment
Windows, AMD Ryzen AI Max+ 395, Radeon 8060S gfx1151, PyTorch 2.15.0+rocm10.2.0 (HIP 7.17.26434), NumPy, Pillow, requests, ffmpeg and matching hipcc/rocPRIM.

## Data preparation (local NC research only)
1. Obtain Meta Neural 3D Video scene files from https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0. Place sear_steak.zip under research_data_neu3d/; the following downloader obtains both official numeric model files and Coffee Martini scene zip. Never execute downloaded .pt files.
2. Run numeric downloader and explicit-name extraction:
   
       python official_cps_download.py
       python official_cps_extract.py sear_steak
       python official_cps_extract.py coffee_martini
       python official_cps_decode_full.py

The downloader verifies official SHA256 LFS object IDs for both CPS NPZ files. It reads official JSON only and does not fetch any .pt file. The original Sear video zip is expected at research_data_neu3d/sear_steak.zip. Preserve raw data locally.

## Build
Use hipcc in the project directory:
   
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_official_cps.hip -o rdna_official_cps_ref.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_official_cps_v2.hip -o rdna_official_cps_v2.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_official_cps_opt.hip -o rdna_official_cps_opt.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_official_cps_sentinel.hip -o rdna_official_cps_sentinel.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_official_cps_indexed.hip -o rdna_official_cps_indexed.dll

Each generated HIP source is included; the construction scripts document incremental changes from our prior independent Stage2 HIP code.

## Benchmark (official fixed protocol)
Execute without any competing GPU workload:
   
    python -u official_cps_benchmark.py sear_steak --label baseline_v2
    python -u official_cps_benchmark.py coffee_martini --label baseline_v2
    python -u official_cps_tune.py sear_steak
    python -u official_cps_tune.py coffee_martini
    python -u official_cps_exact.py sear_steak
    python -u official_cps_exact.py coffee_martini
    python -u official_cps_corrected.py sear_steak
    python -u official_cps_corrected.py coffee_martini
    python official_cps_aggregate.py

**Warning:** baseline_v2 retains the historically observed two-pass count/emit inconsistency for comparison. Use the corrected sentinel or temporal index path for accurately preserved tile lists. official_cps_corrected.py checks all 300 frames against the corrected reference, computes PSNR, and measures four rounds of 300 frames excluding first 11 each. No model training or camera-specific holdout color fit is performed.

official_cps_tune.py includes rejected microtile variants (strict maximum error gate fails); do not treat them as selected. official_cps_exact.py contains diagnostic sweeps; its original-baseline parity gate rejected the sentinel because the historical baseline has the rare tile-key bug. The corrected benchmark is the accepted rigorous result.

GPU event intervals include host count-readback stalls. E2E includes render-call and event synchronization. Both exclude model loading, image decode, output transfer, display and temporal index preparation. See the Japanese report and the aggregate numerical JSON.
