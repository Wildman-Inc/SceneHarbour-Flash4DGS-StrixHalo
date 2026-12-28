# Stage18 on AMD Radeon RX 6900 XT (RDNA2 / gfx1030)

Same frozen, independently trained Sear Steak model, 779,726 Gaussians, 1352x1014, 300 timestamps at i/299, 128 temporal candidate bins. Model and calibration/data were verified by SHA256 on both machines and remain local under ignored outputs/research_data_neu3d; no non-commercial model/data is distributed. Build/source baseline is v0.18-stage18 (787121a).

## Environment and reproducibility

Windows 11 Pro, AMD Ryzen Threadripper 3990X (64 cores, 128 logical threads), DDR4-3200, RX 6900 XT 16GB, driver 32.0.21045.35002, PyTorch 2.13.0+ROCm10.0.0, HIP 7.15.26333. This is a different driver/runtime from Strix Halo's ROCm10.2. No global package, GPU power, clock/affinity, or registry changes were made. Existing remote-desktop video codec-engine load was observed; independent compute activity was not observed before benchmarking. The theoretical GPU specs are 80 CUs, 16GB GDDR6, 512GB/s and 128MB Infinity Cache ([AMD product](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6900-xt.html)); 3990X vendor specs [AMD product support](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen-threadripper/ryzen-threadripper-3000-series/amd-ryzen-threadripper-3990x.html).

```powershell
./build_stage18_rdna2.ps1
python stage18_rdna2.py        # train-camera timing and exact parity selection, no held-out RGB
python stage18_rdna2.py --final # frozen selected config; all held-out timestamps
```

Required local inputs: the same Stage18 final_4dgs.npz at outputs/stage18_filtered_prune2_250/final_4dgs.npz, original views.npz camera/rotation/focal/train arrays at research_data_neu3d/sear_steak_full/views.npz and local rights-cleared cam00_rgb_1352x1014.npy at research_data_neu3d/official_flash4dgs/sear_steak/. Calibration-only NPZ with equivalent arrays is sufficient. Windows MSVC14.52 cmath/LLVM23 HIP overload collision was solved by local ignored header overlay generated from installed SDK; global installed header unmodified. The default gfx1030 wave32 kernels compiled. Explicit wave64 compile crashed the existing clang frontend and is excluded; this is not evidence of hardware capability or measured relative performance.

## Selection

All three variants (native one-call full-key prefix, stable reduced-bit prefix, stable reduced-bit prefix + existing exact early-cutoff blend) passed synthetic equal-depth tie + forced capacity-overflow and 37 training timestamps x fixed/moving RGB/key parity. Native full-key did not improve moving short A/B. Stable prefix mode 4 with blend 1 (block-wide safe early terminal cutoff, no model alteration) was chosen before held-out quality access. Training short paired synchronized gain +8.51% fixed / +11.51% moving. Stable prefix mode 4 blend 0 was also tested, +11.53% fixed / +3.10% moving, lower product of fixed/moving gains.

The selected configuration reuses the independent Stage18 stable radix optimization (sort bits 20..63, exact slot order on ties) with occupancy-friendly exact early termination. No temporal, geometry, opacity, LOD, precision, resolution, or model substitution.

## Quality and timing

PSNR **34.0279032645 dB**, RGB8 rounded **34.0137745029 dB**. Strix Halo same model 34.0279032998 /34.0137745544 dB. Full sentinel reference vs native indexed renderer max RGB delta and RMSE 0. All 300 fixed cam00 + 300 continuously moving poses compared to the same local indexed base show full packed key/order and RGB bit-exact parity. Moving path has no ground-truth PSNR claim.

Four interleaved timed passes per arm, each 300 frames minus first11, 1s warmup; plain synchronized and GPU event/event-wall measurements separate. Reported FPS is 1000/mean frame latency, not mean instantaneous FPS. No asset preparation, model upload, camera upload, GT, readback or display in timed render protocol.

| Workload/metric | Base | Selected | Gain |
|---|---:|---:|---:|
| Fixed plain synchronized FPS |731.635|776.806|+6.17%|
| Fixed GPU stream FPS |870.034|1016.932|+16.88%|
| Fixed event-wall synchronized FPS |779.272|829.412|+6.43%|
| Moving plain synchronized FPS |735.725|775.530|+5.41%|
| Moving GPU stream FPS |868.937|1011.679|+16.43%|
| Moving event-wall synchronized FPS |780.562|825.214|+5.72%|

Fixed/moving median reserved pairs 626041/635073 identical to prior. Fixed plain p95 1.6375→1.55025ms, GPU p95 1.28020→1.04032ms; moving plain p95 1.61710→1.53520ms, GPU p95 1.26092→1.04613ms.

A separate run with the exact historical Stage18 timing protocol (4x289, event wall includes record/sync) measures **1008.767 GPU stream FPS / 815.154 synchronized FPS**, vs Strix Halo **524.607 / 488.942** (separate machine/run): 1.923x /1.667x. All four RX6900XT passes in range 1004.983–1011.570 GPU, 813.139–817.509 synchronized. The 512/273=1.875 theoretical bandwidth ratio is a rough heuristic only; Infinity Cache, architecture, compiler, CPU, drivers, and workload affect the result.

## CPU/PCIe bottleneck evidence

Baseline training-path median per-stage GPU event intervals: projection .09850ms, tile count .03117, scan .05146, emit .25039, radix sort .17020, compose .56149. Count CPU readback wait .22585ms includes GPU wait and transfer/synchronization, not pure CPU compute. Compose dominates the kernel path; sort+emit is also significant. On the fastest fixed paired run, event-wall minus event interval increases from ~0.134ms to ~0.222ms; native GPU speedup is partly absorbed by host/driver/readback and synchronization overhead. The two timing measurements do not isolate Zen2 IPC or establish sole CPU causality.

Thread-pool sample (4 CPU threads default, same train-side timestamps): 1 thread 683.4FPS; 4 threads repeated 709.0/746.1; 16 threads 720.0. These short samples are subject to clocks/order effects and not evidence of a winning affinity setting. Per-frame render uses small serial dispatch, not a 64-core CPU parallel compute workload. No persistent affinity change.

Pinned host-device 64MiB synchronous wall copy benchmark: H2D 2.616ms / 25.66GB/s; D2H 2.622ms /25.60GB/s. 4MiB H2D .3765ms/11.14GB/s; D2H .2973ms/14.11GB/s. HIP event-only copy timings were not used for bandwidth because their apparent rates were physically implausible. All steady-state Gaussian data and working buffers are GPU resident: these copy costs are not added to render FPS. Display/readback-inclusive playback will be lower.

Local reports: ignored outputs/stage18_rdna2/screen.json and final.json. No new external publication or dataset redistribution.
