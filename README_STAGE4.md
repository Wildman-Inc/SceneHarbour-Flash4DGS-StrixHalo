# Stage 4 — independent Sear Steak reconstruction

Noncommercial research only. No source footage, calibration data, official or derived models, or previews are distributed. The archived Stage 4 training and evaluation code ran on MS-S1 Max, Windows/gfx1151 with ROCm SDK 10.2.0, PyTorch 2.15.0+rocm10.2.0 / HIP 7.17.26434. Install matching dependencies and compile the independent kernels with `build.ps1`. OpenCV (`vendor_cv`), NumPy, Pillow, SciPy and FFmpeg are needed for dataset preparation.

## Reproduce

Obtain `sear_steak.zip` from the [Meta Neural 3D Video release](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0), follow CC BY-NC 4.0, and put the ZIP under `research_data_neu3d/`. The independent learning path does not download any official model weights. The following preparation commands regenerate the train-side calibration used by Stage 4 and decode the 20 training cameras at full aspect/half source resolution. The split excludes cam00 from training. Do not use held-out images for hyperparameter selection.

```powershell
python -m pip install --no-deps --target vendor_cv opencv-python-headless
python official_cps_extract.py sear_steak
python prepare_neu3d.py --res 112 --frames 300 --stride 5 --max-cam 20 --name sear_steak_full
python stage4_decode.py
python stage4_init.py --target 190000 --width 512 --height 384 --refs 8 --anchors 13 --planes 56 --neighbors 4
.\build.ps1
python -u stage4_train.py --name stage4_fullres_190k_512_7k --steps 7000 --patch 512 --batch 4 --points 190000 --warmup 250 --checkpoint-every 100 --resume-every 250 --band-growth
```

The calibration construction uses training images only, then Stage 4 independently initializes full-aspect multiview depth and geometry. Full 1352×1014 pixels are sampled by patches; the 7k × 4-view full image training of the paper is not replicated. The model is selected by fixed internal train-camera validation. To resume after an interruption, inspect `outputs/stage4_fullres_190k_512_7k/` and rerun the identical command with `--resume outputs/stage4_fullres_190k_512_7k/resume_state.npz`. This state is atomically saved every 250 updates. Keep only one trainer active.

After the training has completed, decode the held-out source and evaluate:

```powershell
python stage4_prepare_holdout.py
python -u stage4_evaluate.py --name stage4_fullres_190k_512_7k --require-complete
```

The decoder places raw local pixels under the historical `official_flash4dgs/sear_steak/` evaluation cache name; it does not load or fetch any official CPS weights. The evaluator uses the independently calibrated held-out camera, not the official JSON calibration. It records all 300 frame PSNRs and four timing passes excluding the first 11 frames each, P95 latencies, index preparation time, patch coverage and corrected sentinel-vs-indexed parity. Do not benchmark concurrently with another GPU workload.

See [Stage4 report (JP)](RESULTS_STAGE4_JA.md), [safe aggregate data](reports/evidence/stage4/), and the separate [official checkpoint compatibility benchmark](README_OFFICIAL_CPS.md). The newly convenience-wrapped held-out decoder uses the same decoding recipe as the measured run; the measured run decoded held-out frames as part of the earlier interoperability setup, before independent trainer execution, but the trainer never accessed them. No pre-trained weights or NC assets are required or included in the source publication.
