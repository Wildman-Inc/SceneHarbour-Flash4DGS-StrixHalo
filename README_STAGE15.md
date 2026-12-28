# Stage15: upstream-aligned independent Flash4DGS trial

Reference pinned to https://github.com/BinCVER/Flash4DGS/tree/f7fb06749a4bed65e61614422fa6e565e253f08f (Apache-2.0 root; CUDA rasterizer and MIT fused-ssim remain separate upstream dependencies). The code here was independently written using the upstream public method and existing SceneHarbour HIP renderer; no upstream source or model weights vendored. Research data and derived models remain local/noncommercial.

## Controlled opacity experiment

Two 800-step arms start from the exact same Stage14 D 300k initialization, preserve 7k horizon and all other Stage14 settings, including decaying LR multiplier. Axis changed only: nominal opacity LR .003 versus .025. These are isolated nominal rates under the Stage14 multiplier, not the official constant opacity schedule.

| Arm | Raw train PSNR dB @800 | Gain-adjusted train PSNR dB @800 | Points | SH band 1 count |
|---|---:|---:|---:|---:|
| .003 |24.427974|25.067375|318000|56360|
| .025 |25.774684|26.671420|318000|0|

Gain-free validation improves +1.346710dB, exposure-adjusted +1.604045dB. All selection uses independent 40 train-camera validation pairs (no cam00).

## Full official-aligned recipe

- Pinned source n3dv.sh: 1352×1014, four train views per step, 7k, sigma_t=.035, no configured point cap, stock densification, both main and SH unstrided, sparse verified growth.
- Independent D seed and F seed (first-frame MVS KNN3; F opacity .1 and uniform t∈[-.1,1.1], matching official initialization parameters; D preserves Stage14 opacity .3 and empirical temporal multiset). Both 800-step trials use same full recipe and train-only selection, resume winner with complete optimizer/time score/camera-gain state (no holdout until final 7k).
- LR: opacity .025 constant; position .00016×camera extent →.0000016×extent exponential 7000 steps; time .012/299 constant; log spatial and temporal scale .005; DC .0025 and rest .00025; Adam β=(.9,.999), eps=1e-15, global main-group step with dense zero-gradient momentum updates and active prefix for SH rest. Separate global SH phase counter starts when non-DC rows active. Rotation equivalents for conditional velocity/off-diagonal Cholesky use nominal .001 scaled according to local geometry/time units; this differs from SO(4) double quaternion coordinates.
- Gaussian 11×11 sigma1.5, zero padding SSIM, FP32 centered moments for cancellation stability, 0.8 L1+0.2 (1−SSIM). Full random loss abs delta5.96e−8, gradient rel4.38e−7; 40.23ms→5.49ms. Correlated abs5.59e−9, gradient rel5.55e−7; 39.96→5.59ms. Flat tiny FP64 reference abs9.31e−10, gradient rel2.66e−5; earlier naive FP32 second moment subtraction failed flat gate, corrected via centered moments.
- Native NDC projected center gradient (not world-space); per-step visibility-normalized sum of gradient norms then training-window mean threshold .0002. Small points clone with parent unchanged and child Adam zeros; larger points draw two jointly sampled children conditional Gaussian: dt=σt zt, dx=L zxyz+v dt; scale conditional L and temporal σ divide1.6, velocity/appearance/opacity inherited, original parent removed. Max spatial marginal eigen-radius proxy for upstream SO(4) per-axis scales. Densify 600..3400 every100; opacity decay .998 visible only step>500 and <3500; opacity<.005 prune. No arbitrary per-event top-k; safety abort >3M or VRAM guard rather than pretend no limit. Native packed index requires <=2^20 active points per view and <=32M pairs; explicitly different from CUDA implementation.
- Official-like pre-optimizer topology edits remap old gradient IDs, newborns get zero gradient and zero moments; global optimizer time retained. Rig guard uses prior near/sweep/time support logic, a documented approximation. Final consistency prune at4200,4900,5600,6300: 10 deterministic train observations, high-error pixels from per-image min/max normalized mean L1 residual >.1; integer coverage counts for actually composited particles in independent HIP raster; per-view photometric loss weighted aggregate, min/max normalize, opacity<.1 OR score>.9; do not empty model. No held-out criterion.
- Prior verified 8/2/2 independent SH proposal schedule (570..3210 every80) retained as an approximation to upstream online allocator; proposal step .05 and relative loss margin 1e−4. Official source uses independent SO(4) parameterization, own CUDA rasterizer, exact COLMAP MVS and additional packed SH implementation, all differ here. Full result is an independent official-method-aligned trial, not exact reproduction.
- Tests: actual topology 1 clone/1 split/1 opacity prune, parent preserved and newborn moments reset; dense Adam μ reference max delta4.31e−9; coverage exact 2014/2014 pixels in synthetic test. Geometry clamps and conditional coordinate LR adaptation keep native covariance safe; no claim bitwise equivalence to upstream CUDA.

## Reproduction

    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared stage15_loss.hip -o stage15_loss.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared stage15_raster_metric.hip -o stage15_raster_metric.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared stage15_adam.hip -o stage15_adam.dll
    python stage15_loss.py
    python stage15_ops_gate.py
    python stage15_opacity_supervisor.py
    python stage15_official_supervisor.py

Input local rights-cleared independent Stage14 seed files and dataset paths as in Stage14 README. Output names unique. Do not run GPU experiments concurrently. Supervisor selects maximum train raw PSNR at step800, resumes selected seed exactly to7000 then evaluates only final 7000 checkpoint on cam00 all300 frames with synchronized renderer timing. Official benchmark timing excludes portions of training and uses actual RTX4090; compare only measured full wall time and explicitly declare differences. Full Stage15 pilot/7k results pending at report creation.

### Windows checkpoint recovery

After step6680, a transient Windows sharing violation on atomic summary.json rename stopped the original run before the next checkpoint. The durable step6500 checkpoint was independently checked (state and summary step match, full Gaussian moments/camera gain+Adam/temporal stats present). A Stage15-local retry on PermissionError protects report renames. Resume supervisor continues only the selected D run from step6500 into a unique output directory; no prior model or training output overwritten. The final evaluation remains guarded until all 7000 steps finish. Report both logical checkpoint cumulative elapsed and actual rework; the transient I/O event is not a model or GPU failure.

## Final Stage15 independent 7000-step result

Both official-aligned pilots completed. D raw 26.716826 dB/gain 27.799264 dB after density step800, 375,466 points. F raw 26.678855/gain27.700475 dB, 345,467 points. Predeclared exact-step800 raw selection chose D by 0.037971 dB; this narrow difference does not establish seed superiority (at750, F slightly higher). The selected arm was resumed from800; a transient Windows sharing violation after6680 was recovered from checked checkpoint6500, with no held-out access before final7000.

| Stage | Held-out RGB float PSNR dB | GPU FPS | Synchronous E2E FPS |
|---|---:|---:|---:|
| Stage14 selected full |30.913638|653.411|596.935|
| Stage15 final7000 |**33.878974**|**517.165**|482.926|

Stage15 gains **2.965337 dB** over Stage14; the paper's reported RTX4090 Sear Steak offline score 34.17dB is within 0.291dB of this float RGB score (RGB8 round-quantized 33.865300, gap0.305). The upstream train-log per-channel PSNR convention gives34.514109dB, not directly interchangeable with offline PSNR. 300/300 held-out frames evaluated once at fixed final iteration; exact indexed-vs-sentinel parity max delta/RMSE both zero. 4×289 timed frames, sync E2E 482.926 (<500), GPU-only 517.165 (>500). No claim of identical upstream CUDA speed or 500+ sync result.

Final raw training PSNR 31.794801dB, gain-adjusted36.131959dB (gain is training-only); 795,611 Gaussians, 2.121875 mean SH coefficient rows, temporal sigma3.789517 frames median. Topology peaked1.297M then four coverage-based prunes removed401,288/37,430/31,568/28,621, plus independent rig guards. Logical trajectory cumulative time2452.657s including selected pilot (40m52.7s), excluding approximately61s lost work and startup after transient I/O recovery. The observed total experiment wall time includes two opacity arms and the additional F pilot and must not be equated to that number. The original reference RTX4090 83s benchmark uses different implementation and reported scope. Source/aggregate evidence: reports/stage15_training_summary.json, status completed. The model/checkpoints/NC frames remain local.

Camera gain Adam epsilon in this independent path is 1e−15, whereas the upstream camera tone group uses PyTorch default 1e−8 (model Adam uses official 1e−15). This is another explicitly retained minor discrepancy.
