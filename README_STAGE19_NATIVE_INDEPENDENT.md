# Stage 19 native C++/HIP: independently trained Stage 18 model

This is a separate benchmark of the selected Stage 18 independent model (779,726 Gaussians, 1,652,764 SH coefficient rows), **not the paper's original CPS checkpoint**. The original training weights, reference images, camera poses and data are not distributed. The native C++ executable directly reads the Stage 18 uncompressed NPZ, checks its original SHA-256 and stored member CRC/shape/dtype, computes the original lower-triangular conditional covariance L*L^T, time-width and opacity using FP32 host math, uploads persistent arrays, and renders with the same Stage19 native HIP code. No Python is invoked during model read, normalization, inference, timing or PSNR.

The Stage18 model's independent LLFF camera must be used: the original author's CPS camera is in a different coordinate frame. Desktop has an uncompressed 4-field views.npz; MS-S1 has a compressed 9-field archive. For the latter only, export 13 canonical float32 camera values once; the C++ reader checks their 52-byte SHA. Both hosts use exactly the same model, G/C/O normalized SHA and camera SHA (see aggregate), including the same canonical 13 floats. Cross-device RGB and sorted valid-key SHA on sampled frames 0,150,299 match exactly. Each session passes all 300 local mode0/mode4 RGB and packed-key parity gates with max delta/RMSE zero and identical key counts/order. Tiny PSNR differences relative to historical Torch GPU normalization (<0.000003 dB), and between C++ devices (~0.000000015 dB), are not quality changes.

## Reproduce
The existing official Stage19 default is preserved (quality-only original CPS regression on RX exact). Use the appropriate build_stage19_native*.ps1 script, with local rights-authorized data:
 
    stage19_native.exe <official Sear GT folder> <report.json> --independent <Stage18 final_4dgs.npz> --independent-camera <independent views.npz or 52-byte canonical camera raw> --blend 0

For compressed original independent camera archive only:
 
    z = np.load(views_path, allow_pickle=False)
    assert not z['train'][0]
    np.concatenate([z['camera'][0], z['rot'][0].ravel(), z['focal'][:1]]).astype('<f4').tofile(rawpath)

Data preparation is outside the timed path. The raw camera and all models/data stay local. The 300-frame GT hash gate remains the same as the official CPS benchmark. Fixed heldout cam00, 1352x1014, 4 passes x 289 measured frames per session (first 11 discarded), alternating paired arms, separately synchronized wall/event/GPU intervals. Mode 4/1 is separate; mode 4/0 allows identical configurations between AMD devices. No per-frame GT/image readback is timed.

| Device/session | GPU event FPS | Plain sync FPS | Event-wall FPS | Float PSNR dB |
|---|---:|---:|---:|---:|
| RX6900XT mode4/0 run1 | 975.27 | 757.15 | 781.19 | 34.027901 |
| RX6900XT mode4/0 run2 | 932.08 | 668.57 | 732.99 | 34.027901 |
| **RX6900XT mode4/0 pooled** | 953.19 | 710.11 | 756.32 | 34.027901 |
| RX6900XT mode4/1 separate | 936.82 | 715.33 | 739.11 | 34.027901 |
| 8060S mode4/0 run1 | 494.75 | 521.45 | 454.97 | 34.027901 |
| 8060S mode4/0 run2 | 494.35 | 519.45 | 452.14 | 34.027901 |
| **8060S mode4/0 pooled** | 494.55 | 520.45 | 453.55 | 34.027901 |

Pooled via frame latency (2,312 frames per timer per device). GPU stream interval includes internal count-readback stalls; GPU and plain wall rates were independently timed, so it is not valid to subtract them as if contemporaneous. Median reserved pairs: 626,041. RX observed UI/browser 3D activity (peak individual sampled engine 5.22%, 10.68%, 5.44% in respective runs), with no competing compute above 1% observed or Angelo process. Strix no separate engine >1% observed. These sparse observations cannot prove exclusivity; no user processes stopped, no global settings changed. RX range is intentionally retained, not peak-only cherry-picking.

RX/8060S same-mode pooled GPU ratio 1.927x; plain sync ratio 1.364x. Prior Stage18 RX Python/DLL mode4/1 paired 1016.93 GPU / 776.81 plain / 829.41 event-wall (separate session); current native mode4/1 is 936.82 / 715.33 / 739.11. Prior Strix Stage18 historical GPU/event-wall legacy protocol 524.61 / 488.94 FPS (not same mode/timer protocol). These remain separate and cannot isolate a causal C++-only speedup/slowdown. RX 3990X host overhead is possible but not isolated by these tests. The independent model has more Gaussians than the author CPS but differently structured temporal activity/compositing; do not compare to author RTX4090 FPS as a same-weight result. The official CPS graph is unchanged.

Sanitized aggregate: stage19_native_independent_summary.json. No checkpoints, video, raw camera parameters, local logs, SDK binaries or data distributed.
