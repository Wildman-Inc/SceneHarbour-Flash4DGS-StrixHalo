# Stage3 experimental local-only training (AMD Strix Halo)

## Scope
Independent paper-inspired SceneHarbour implementation. The official Meta Neural 3D Video Sear Steak data (NC license) and all derived checkpoints and images remain on the MS-S1 Max; do not upload them. The final camera cam00 (60 images) is excluded from initialization, training, checkpoint selection and pruning. Stage3 public-source changes are separate from the Stage2 archive.

## Reproduce (pre-driver/PyTorch update)
Existing Windows ROCm HIP 7.14.60850 and PyTorch 2.13.0a0+rocm7.14.0a20260603.
Run under the project directory. Uses the existing Stage2 extracted dataset and calibration.

    python -u stage3_decode.py --res 224 --workers 6
    python -u stage3_gradcheck.py
    python -u stage3_mvs_init.py --res 224 --grid 40 --cams 6 --anchors 7 --planes 48 --neighbors 4
    python -u stage3_train.py --res 224 --steps 700 --warmup 200 --batch 4 --patch 64 --checkpoint-every 100 --name stage3_mvs24k_224 --new-init research_data_neu3d/sear_steak_stage3_224/mvs_init.npz --points 24576 --temporal-sigma .16 --opacity-init .3 --color-lr .002 --opacity-lr .0005 --geom-lr .000025 --cov-lr .00001 --ssim 0
    python -u stage3_evaluate.py neu3d_sear_steak_full --quality-only
    python -u stage3_evaluate.py stage3_mvs24k_224
    python -u stage3_prune.py
    python -u stage3_evaluate.py stage3_pruned_14336_cost6

Distinct output directories required on re-run; preserve pre-update JSONs. Evaluator uses the precompiled HIP v5, v8 and alpha DLLs from Stage2 (thresholds 1e-6/1e-5/5e-5/1e-4/3e-4).
Post-update benchmark must use exactly this same 14,336-point checkpoint, same cam00 pose and time range, same 1014x1014 square resolution, and same alpha quality gate. It computes central-range speed (three batches of 10), plus 3 repeated full-timeline batches (every second frame, 30 timestamps). The former matches Stage2. Also computes 60-frame heldout PSNR at 112x112 and 224x224.

## Stage3 methods
1. 21 cameras x 60 timestamps decoded to 224x224 in 30.5s, preserving the original Stage2 camera calibration and holdout. Stored uint8 image data locally.
2. For 42 training-side reference views (7 temporal anchors x 6 camera views), 48 inverse-depth planes, 4 nearest training cameras, local 5x5 photometric matching and robust top-3 aggregation; SIFT triangulated depth prior with confidence-adaptive fusion. 66,638 candidate points after 3D+time voxel deduplication.
3. 24,576 points, temporal sigma .16, lower opacity init (.3 logit), 64x64 patches, 4 independent camera/time views per optimization step. No holdout leakage, 20 training-side internal checkpoint validation observations excluded from gradient updates. DC fast path, exact analytic alpha compositing derivative (reverse prefix/tail accumulation, no division by accumulated T). Random forward parity exact, alpha gradient max diff 4.77e-7, color gradient exact; same real patch Adam 10 updates reduced MSE .005732 to .004036. Warm-start Stage2 random-view 112x112 training failed training-side gate, rolled back to step0.
4. 700 steps at 224x224, 124.855s. Training-side PSNR 19.425 -> 20.527 dB, internal MSE .013604 -> .010338. Independent cam00 full 60 frame mean PSNR at 112x112: 23.044 dB vs Stage2 20.836; at 224x224: 22.237 dB vs Stage2 20.372 (+1.865 dB). Still visually blurred vs paper, not full-resolution reproduction.
5. Native fixed-frame speed: 24,576 points, alpha1e-4 gave 390.49fps central / 458.39fps full timeline (gate pass, 5.43e-4 maximum error, 4.19e-5 RMSE); alpha3e-4 full timeline 533.64fps failed gate (1.21e-4 RMSE), not selected. Quality gate max <0.5/255 AND RMSE <1e-4.
6. Training-only importance pruning: sum actual compositing weight across 100 train observations, penalty projected tile count^0, ^.3 and ^.6, independent 20 training-side internal gate PSNR loss <=.15 dB. Selected 14,336 points (41.7% reduction from 24,576) by minimum count then maximum internal PSNR: exponent .6, 20.420655dB vs 20.526876dB unpruned, loss .10622dB. 12,288 points failed internal gate.
## Final selected pruned model

- 14,336 points, 41.7% removal from 24,576; 16.7% more primitives than Stage2.
- Heldout cam00, 60 sampled times: 112-square 23.001 dB (Stage2 20.836), MSE .005022; 224-square 22.173 dB (Stage2 20.372), MSE .006072. Dense 24K model 22.237 dB at 224.
- Native 1014x1014, pre-update benchmark; central 3x10 frames, full timeline 3x30 frames, independent image parity at the same full timeline 30 frames against V5. Times explicitly follow benchmark scripts, no statement of display throughput.

| Variant | Central FPS | Full-timeline FPS | Max RGB delta | Max RMSE | Gate |
|---|---:|---:|---:|---:|---|
| V5 | 224.0 | not measured | 0 | 0 | reference |
| V8 | 271.5 | 277.5 | 1.19e-6 | 9.57e-8 | pass |
| alpha1e-6 | 415.7 | 489.0 | 5.60e-6 | 4.12e-7 | pass |
| alpha1e-5 | 506.5 | 564.6 | 5.04e-5 | 3.99e-6 | pass |
| alpha5e-5 | 626.6 | 730.1 | 2.54e-4 | 2.03e-5 | pass |
| alpha1e-4 | **688.6** | **784.0** | 5.32e-4 | 4.06e-5 | pass |
| alpha3e-4 | 809.7 | 887.8 | 1.87e-3 | 1.22e-4 | **FAIL** |

Selected practical precision setting alpha1e-5 (passes 500fps central; low parity error); faster alpha5e-5 and 1e-4 also pass the current gate but are approximate. The 688.6fps is 1.149x Stage2's 599.2fps central, despite more Gaussians and better true heldout PSNR. No claim of full original-paper quality. Model was 224x224 trained; 1014x1014 is native rendering performance.

Pre-update JSON backups are stage3_eval_preupdate.json in each model directory. Post-update runs write stage3_eval.json.
