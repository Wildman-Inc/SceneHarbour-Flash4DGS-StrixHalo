# Stage18 contribution metric contract

Independent implementation derived from mathematical description in Fast4DGS, https://arxiv.org/html/2612.21437v1 (Sections 4.3–4.4, equations 18–19 and 22). No upstream code reused. This module does not implement the full paper's block Newton or training pipeline.

Build on the tested Windows gfx1151 ROCm 10.2 toolchain:
```powershell
hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared stage18_contribution.hip -o stage18_contribution.dll
python stage18_contribution_gate.py
python stage18_contribution_gate.py --real # requires private local Stage15 checkpoint and train-only dataset
```

`measure(local, levels, cam, R, t, fo, target, h=H, w=W, top_fraction=.25)` yields local-index GPU tensors:
- mass: unnormalized full-view sum of actual compositing weights w=T*alpha, no error gate.
- error_mass: sum over selected highest-MSE 16x16 tiles of (tile mean squared RGB / valid tile pixel count) * sum(w within tile). Mean across RGB introduces a common factor 1/3 versus the paper's channel-sum. Ties in tile score resolve by lower tile ID. Edge tiles use actual valid area. Aggregate this over all observations and divide by number of observations (Eq22), not number visible.
- mass2: sum(w*w), usable as part of a future fixed-geometry color solve; not a full Hessian.
- visibility: exact integer number of pixels that actually include the Gaussian after renderer early cutoff; count views/time bins by visibility>0. Keep time-bin coverage independently in the trainer.
- radius: maximum projected NDC support half-axis converted to pixel units, zero for undrawn primitives.
- pairs_per_point and valid_pairs: count non-sentinel packed binner keys. pairs_reserved_per_point and pairs include rejected compact-ellipse sentinel entries; these are allocation not actual valid pair counts.
- image_loss: raw L1 (mean absolute RGB), not the weighted training photometric loss. sum_mass_expected: float64 reduction of 1-T. replay_trans_max_abs: equality check against the native forward transmittance.

Existing native compact-ellipse tile support, sorted 64-bit depth/id keys, float alpha threshold, early termination, and last-used per pixel are held unchanged. The metric replays actual forward contributions, independently reconstructing final transmittance. It deliberately does not credit a Gaussian that triggers the renderer's early-stop cutoff and is excluded from color compositing. Wave-reduced FP32 atomic sums may vary in last few bits; the rendered image, visibility, and per-pixel replay transmittance are exact against the same native path.

Gate results (gfx1151, single real train-only observation, no held-out camera access):
- Four synthetic cases: empty/zero pair, partial edge tile/depth tie, saturated occlusion and early stop, and >256 candidates per tile. FP64 CPU integration fixes the existing compact tile candidate support and independently orders depth ties by point ID. Max RGB error 9.18e-7; max error_mass absolute difference 4.82e-9; visibility exact in all cases; native replay final T and RGB bit-exact.
- One 1352x1014 training frame: 86,444 candidates, 71,902 actually visible, 495,944 valid tile pairs (764,759 reserved). Global mass replay relative conservation error 5.41e-9; 44,412 positive error-score points. Existing model native output exact, raw PSNR35.48858 dB. This is a correctness test only, not held-out quality or inference performance evidence.

Reported pruning/reallocation quality, timing, candidate counts and p95 distributions require the independent training/evaluation stage. This code does not redistribute any model weights/data or implement the paper's second-order optimizer.
