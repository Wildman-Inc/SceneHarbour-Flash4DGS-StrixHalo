# Stage16: SO(4) covariance and dense first-timestamp initialization

The mathematical and data-protocol reference is [Flash4DGS f7fb067](https://github.com/BinCVER/Flash4DGS/tree/f7fb06749a4bed65e61614422fa6e565e253f08f), Apache-2.0 root. This is independently written mathematical code on the existing HIP renderer, not copied upstream source or a byte-equivalent implementation. Neural 3D Video source is noncommercial; original frames, generated point-cloud/model arrays, intermediate checkpoints and renders stay local.

## Covariance
- Learn two raw scalar-first quaternions, both initialized identity, normalize in the forward pass. Their left/right quaternion action on R4 yields SO(4); reverse basis maps quaternion scalar slot to time (same documented convention).
- Learn four log axis scales and centers. Q diag(s) gives the joint covariance; form the exact conditional mean velocity and conditional 3D covariance by orthogonally projecting the spatial factor rows away from the time row. Row-wise Gram-Schmidt provides a short differentiable Cholesky decomposition without subtractive cancellation. Conditional center = xyz + v(t−mt), temporal Gaussian uses marginal time variance.
- Actual optimizer LR .001 on dimensionless raw left/right quaternion coordinates, versus Stage15 surrogate scaled conditional velocity and off-diagonal LR. Existing dense/global Adam remains for other groups. Quaternion normalization is forward-only, not an optimizer-state rewrite. Split samples from the full joint 4D factor and divides all four axis scales by1.6. Clone/split threshold uses max spatial scale axis rather than Stage15 conditional spatial covariance proxy.
- Same native raster, projection support/near plane, camera gain, adaptive coefficient growth, guard/filter, LR schedules, dense Adam for other groups, 4 full-resolution train views, 7k horizon. Existing safety clamps in the native projection/optimizer still apply, and this is not the original CUDA rasterizer. Export converts to conditional CPS for the existing inference kernel; preserves raw quaternion and scale Adam in resume checkpoint. FP64 analytic covariance/gradient gate: rotation orthogonality max7.77e−16, determinant error1.33e−15, covariance max8.67e−18, relative gradient3.49e−16. FP32 stress (10k independent random anisotropic Gaussians): conditional covariance relative L2 p99=5.86e−7, max2.06e−6. Actual full-resolution 10-step native smoke succeeded.

## First timestamp dense initialization
The upstream N3DV recipe calls CUDA COLMAP fixed-pose triangulation, undistortion, dense PatchMatch and stereo fusion, radius clipping, deterministic 300k subsample. CUDA COLMAP is not present on Strix Halo; the original archive does not contain that author's generated initial PLY. Independent substitute uses full-resolution first exposure of only the 20 training cameras, calibrated rectification, dense CPU StereoSGBM, left/right consistency threshold1.5 pixels, 3.5mm voxel centroid/color fusion, isolation removal, deterministic 300k sample and KNN3 RMS isotropic scale. This approximates dense MVS but is not identical COLMAP PatchMatch. No test camera or official trained weights are read for initialization.

15 calibrated stereo pairs, 3,230,072 valid observations, 1,996,427 voxel centroids, 1,992,004 after isolation, 300,000 selected; KNN3 scales at p01/p50/p99 = .00348/.00770/.04069 scene units. CPU generation 18.24s. Two seed versions: M holds Stage15 D temporal centers and opacity exactly fixed, changing geometry/color/derived scale only; O independently draws uniform temporal centers in [-.1,1.1] and initializes opacity=.1 as in upstream. All seeds use sigma=.035 and identity rotation.

## Reproduction and selection
Run from repository with the earlier Stage13/14/15 requirements and native HIP binaries built (see README_STAGE15.md), local data and Stage14 D seed prepared. Do not run competing GPU jobs.

    python stage16_so4_gate.py
    python stage16_fp32_gate.py
    python stage16_init.py
    python stage16_hybrid_init.py
    python stage16_supervisor.py

Factorial comparison uses historical unchanged Stage15 D800 control and three new arms: SO4/D, conditional/M, SO4/M; additional SO4/O verifies the fully official-like temporal/opacity seed on new geometry. Same 800-step schedule horizon and fixed RNG; ranking is exact step800 raw PSNR on 40 reserved training-camera observations (not cam00). After M-only pilot failure, added H coverage-aware hybrid before final selection: preserve 182,621 Stage15 D points with distance>0.05 to dense stereo cloud, supplement117,379 M points, recompute KNN3 and retain D temporal/opacity multiset. Both geometries are train-only, median KNN scale .01811. Modified geometry variants must meet matched D raw PSNR (conditional/M vs Stage15 conditional/D, SO4/M/O/H vs SO4/D). SO4/D itself remains eligible covariance trial within 0.30dB of historical control; below gate pauses for review. Selected candidate resumes full optimizer state to7000 and evaluates final checkpoint once on held-out cam00 all300 frames, RGB float and RGB8 PSNR, GPU and synchronized E2E timing, no heldout tuning. Predeclared released Stage14 exact wave6/c1 renderer also evaluated during the same 300-frame pass: every valid depth/ID key and every RGB output must be bit-identical to indexed reference before interleaved timing; otherwise reject its timing. It is not used to select or tune the model. Stage15 33.878974dB/517.165GPU/482.926sync reference stays intact, and stage16 cannot silently replace it unless measured results justify that.

HF checkpoint repository lists final 7k point clouds/CPS only, not the initial PLY; no final official trained weights used to initialize. Stage16 pilot/full run pending at source preparation.

## Pilot result (800 iterations, no held-out camera used)

| Arm | Raw train-validation PSNR dB | Gain-adjusted dB | Points |
|---|---:|---:|---:|
| Historical Stage15 conditional/D | 26.716826 | 27.799264 | 375466 |
| SO4/D | 26.533076 | 27.573296 | 378917 |
| Conditional/M | 17.009073 | 17.106688 | 331967 |
| SO4/M | 17.891207 | 18.009571 | 336741 |
| SO4/O | 18.136691 | 18.248159 | 322225 |
| SO4/H | 26.450008 | 27.469006 | 378431 |

Dense stereo-only failures are attributable to restricted coverage and smaller supports: D-to-M median/p90 nearest-neighbor distances .0821/.6526 scene units, M-to-D median .0144; M's isotropic KNN scale median .00770 vs D .01933. Stereo only seeds a subset of surfaces, misses broad background. H recovered most quality but remained −0.08307 dB vs matched SO4/D, classified as failed geometry gate rather than silently adopted. SO4/D remained within predeclared historical-control tolerance (−0.18375 dB) and was selected for full 7k covariance trial. The dense initial cloud changes are not selected. All five new 800-step arms completed. Full run resumed from SO4/D step800, optimizer and temporal/gain states intact, no cam00 access before final iteration. Results pending.

Large model inference guard (declared before held-out frame access): the legacy full sentinel key stores a 20-bit point slot, so models above 1,048,576 points cannot use global-index sentinel as the parity reference. Stage16 instead computes exact per-frame candidate IDs independently using FP64 center/sigma threshold and conservative epsilon, preserving sorted global order in compact local slots. Both exact and binned maximum active slot counts are checked within 20 bits, then indexed RGB must agree. Published Stage14 wave6/c1 and baseline use the same 128-bin candidate list and compare actual valid sort keys as well as RGB bit parity. Timing excludes independent reference filtering; no heldout-based selection.

## Completed full 7000-iteration SO(4)/D covariance trial

All selected steps including initial 800-step pilot completed in 3395.596s (56m35.6s logical cumulative selected trajectory, excluding other experiment arms). No recovery/restart necessary beyond planned pilot resume. Evaluation used final step7000 only. 300 independent cam00 frames, 1352×1014, selected model fixed before holdout.

| Trial | Held-out RGB float PSNR dB | RGB8 round PSNR dB | GPU stream FPS | Synchronous E2E FPS | Final points |
|---|---:|---:|---:|---:|---:|
| Stage15 conditional/D | 33.878974 | 33.865300 | 517.165 | 482.926 | 795611 |
| Stage16 SO(4)/D | 33.859737 | 33.845974 | 428.268 | 393.557 | 1611728 |

Stage16 does **not** satisfy the 34dB / 500FPS target or improve Stage15: RGB float quality delta −0.019237dB, GPU −17.19%, synchronous −18.51%, 2.026× final point count. Mean per-channel PSNR is34.577889dB but cannot be substituted for mean RGB MSE PSNR or paper offline metric. Stage15 retains preferred quality/speed tradeoff, unchanged. Stage16's initial dense/stereo geometry variants all failed matched D controls and were not adopted. The official source's CUDA COLMAP generated point cloud is not part of the available dataset/checkpoint archive; exact initial seed remains unverified.

Stage16 SO(4) topology grew to peak2,315,316 points, and four final prunes removed494415/76726/65444/60952 points plus rig guard removals. Final raw train31.506191/gain35.722985, mean SH rows2.277765, temporal sigma median3.114016 frames; Stage15 final raw31.794801, sigma3.789517. The exact step6500 training score was slightly higher than final7000, but not evaluated on holdout. SO(4) parameterization changes optimization dynamics and increases density, even though conversion is mathematically equivalent as a covariance representation.

Large-model reference uses independent exact continuous-time compact candidate selection; max exact active slots195488 and max binned208840, safe within inherited 20-bit keys. Across all300 frames reference vs binned max RGB difference and RMSE both **zero**. The predeclared published Stage14 wave6/c1 exact path also passed all300 RGB and valid sorted key/count bit parity. Paired interleaved synchronous plain timing395.920 →421.693 FPS (+6.51%), but event GPU399.630→381.154 FPS (−4.62%), so no universal speed-up and still below500FPS. Primary historical-comparable baseline timing 4×289:428.268 GPU and393.557 synchronous. No timing includes disk/decode/display. Keep both performance methods explicit.

Next appropriate steps: obtain exact author-generated rights-cleared initial PLY or reproduce their CUDA COLMAP pipeline on compatible hardware (do not seed from their final trained checkpoint), and isolate the density trajectory/scale and screen-gradient update differences. The mathematical SO(4) conversion passes its regression, but matching covariance parameterization alone did not improve this independent renderer/trainer toward target. No heldout-driven hyperparameter tuning was performed.

Source and sanitized aggregate: reports/stage16_training_summary.json (status completed); all noncommercial checkpoints and source images remain local and excluded from Git.
