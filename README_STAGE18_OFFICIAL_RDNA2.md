# Official Flash4DGS checkpoint comparison on RDNA2

This is a separate inference-only evaluation of the author's published original numeric CPS checkpoint, **not the independently trained Stage18 model**. Source: [laputazz/Flash4DGS](https://huggingface.co/laputazz/Flash4DGS), n3dv/sear_steak/point_cloud/iteration_7000/cps_export.npz, LFS SHA256 99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077, 48,995,166 bytes. 450,886 Gaussians, 1,490,111 packed coefficient rows. Local camera JSON SHA256 8e4c31672af8e3e884f3d45ee1c0b057083eb3ff6324c3d79e1a3826b275b052. No original CUDA implementation executed; existing independent HIP code performs numerical CPS decoding and drawing.

After loading with `ckpt('sear_steak')` and `gaussian(v,'official')`, all normalized contiguous array bytes coincide exactly with the Strix Halo experiment:
- G FP32 [450886,18]: b60bba0ab4d7c1727df8610fd9bafe1798714559fb9323b3855d91eddf774643
- C FP32 [1490111,3]: 03b9e997b08d5d5971e9a4bcc29ec3a73a156f53265f941e849e154cf2f752bf
- O int32 [450887]: 68fcebb432a58362c833dc7a685ce0a5697ecbb818fbbe9a9c5548aa514f3501

## Reproducibility

Follow README_OFFICIAL_CPS for obtaining the authorized author's numeric model and Neural 3D Video scene. The model, camera calibration, GT RGB, and all media remain local under ignored `research_data_neu3d/` and `outputs/`. No weights, data, videos or calibration are included in this source distribution. Dataset local decoded cam00 NPY SHA256 1e46dea84611e169ea4a1eabc02c1bb3d4188e628eb624366ea8fffedc03fd27. The N3DV footage license CC BY-NC 4.0 and author checkpoint's separate terms apply; noncommercial research only.

Windows 11 Pro, Ryzen Threadripper 3990X, Radeon RX 6900 XT gfx1030, PyTorch 2.13.0+ROCm10.0.0, HIP7.15.26333. See README_STAGE18_RDNA2 for local compiler workaround and environment details.

```powershell
./build_stage18_rdna2.ps1
python stage18_official_rdna2.py --blend 1 --moving-timing --baseline-standalone
python stage18_official_rdna2.py --blend 0
```

Resolution 1352×1014, 300 original static cam00 labels, timestamp i/299, 128 temporal bins. Four passes ×289 (first11 of 300 discarded per pass). Interleaved baseline/candidate paired runs include 1-second warmups, GPU-event and event-wall measurements separately from plain wall-time passes. Standalone historical protocol is a distinct run; no combination of best individual passes. Model/asset/index construction, output readback, GT transfers and display excluded. Event interval may include host count-readback stalls; not an isolated shader clock measurement. 

## Verified measurements

Quality on RX6900XT **34.1298653142 dB** mean RGB-float frame PSNR, **34.1151995399 dB** RGB8 rounding. Strix Halo matched input **34.129864991 / 34.115199243** dB. Published RTX4090 Sear Steak paper result 34.17 dB /1,930 FPS is a reference reported by authors, not identical timing instrumentation/hardware/environment. Numerical value agreement does not demonstrate equality of implementations.

For each blend mode separately, all 300 fixed cam00 and 300 continuously moving views have exact sorted valid keys and RGB parity against baseline (max RMSE and RGB delta zero). Full-sentinel fixed reference similarly exact. No model or scene-specific training, color fitting or approximation.

| RX6900XT workload / configuration | GPU event FPS | synchronized event-wall FPS | plain synchronized FPS |
|---|---:|---:|---:|
| Mode 4/1 paired fixed baseline |750.482|693.645|709.869|
| Mode 4/1 paired fixed candidate |878.507|739.726|716.182|
| Mode 4/1 paired moving baseline |700.724|610.698|642.038|
| Mode 4/1 paired moving candidate |844.252|684.443|678.352|
| Mode 4/0 paired fixed baseline |709.386|626.831|610.652|
| Mode 4/0 paired fixed candidate |841.992|681.383|648.461|
| Mode 4/1 standalone fixed baseline |701.974|608.434|—|
| Mode 4/1 standalone fixed candidate |817.048|651.147|—|
| Mode 4/0 standalone fixed candidate |851.298|690.960|—|

Mode 4/1 fixed same-run GPU +17.06%, event-wall +6.64%; mode 4/0 fixed GPU +18.69%, event-wall +8.70%. Median reserved pairs fixed 555,679, moving 552,246 (same per respective paired base). Paired baseline varied by run and standalone absolute timing drifted; do not infer which blend is globally faster across machines solely from these separate sessions. The mode4/1 choice was preselected from independent Stage18 RDNA2 model, whereas mode4/0 allows matching Strix Halo's selected mode. Both remain exact.

Strix Halo selected mode4/0 paired fixed 509.768 GPU /456.832 event-wall /460.559 plain; standalone same mode 487.523 /433.289. RX identical mode4/0 paired 841.992 /681.383 /648.461 (1.652x GPU, 1.492x synchronized event-wall from separate machine sessions). RX mode4/1 paired fixed 878.507 /739.726 may be displayed as device-selected configuration alongside Strix mode4/0, with mode distinction identified. Neither can be equated to the independent Stage18 model's 1008.767 GPU /815.154 event-wall measurement.

Local detailed reports: `outputs/official_sear_rdna2/final.json` (mode4/1) and `outputs/official_sear_rdna2_mode40/final.json`. Reproduction script output goes under `outputs/official_sear_rdna2_mode4{blend}/final.json`.
