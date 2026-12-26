# Stage 5 — progressive appearance and density refinement

Noncommercial research only; no raw images, official weights, derived checkpoints or previews are distributed. This is independent reconstruction using the Stage 4 train-selected checkpoint, not reproduction of the authors' training code.

The 200-step pilot uses 40 fixed internal train-camera frames and requires a +0.01 dB gain. The 4,800-step main run uses four train-camera observations per step, 512-pixel native-resolution patches, and 768-pixel patches every fourth step after step 1200. It activates spatial SH prefixes 4/9/16 and dynamic temporal prefixes 32/48 progressively. Gradient/scale-driven spatial splitting increases points from 190k to 340k. Zero-initialized coefficient growth preserves initial appearance; split opacity uses two approximately equivalent alpha contributions. The same fixed 40 internal frames select the best checkpoint; cam00 is excluded from training and model selection.

Prerequisite: reproduce [Stage 4](README_STAGE4.md). Run one trainer at a time on the same ROCm 10.2/HIP 7.17 stack.

```powershell
python -u stage5_train.py --name stage5_sh_pilot --steps 200 --pilot
# Verify internal best gain >= 0.01 dB against its step-zero baseline before proceeding.
python -u stage5_train.py --name stage5_sh_densify --steps 4800
python -u stage4_evaluate.py --name stage5_sh_densify
```

If interrupted, resume the main run with the same arguments plus `--resume outputs/stage5_sh_densify/resume_state.npz`. The evaluation is run only after selecting the checkpoint using train-side data. All checkpoints, frames, and per-frame images remain local.

At 1352x1014 on the 300 held-out cam00 frames, Stage 5 reaches **32.4392 dB**, **364.41 GPU FPS / 343.68 E2E FPS**, versus Stage 4's 30.8802 dB / 696.99 GPU FPS / 640.33 E2E FPS. The official checkpoint independently rendered on the same machine measures 34.1299 dB / 504.48 GPU FPS / 472.04 E2E FPS. Stage 5 closes 1.559 dB of the 3.250 dB gap (48.0%) but sacrifices throughput; 1.691 dB remains. The paper's 34.17 dB / 1930 FPS uses different hardware. Indexed renderer parity is exact over all 300 frames. No claim of equivalent quality or speed.

See [aggregate evidence](reports/evidence/stage5/) for timing passes, PSNR, internal training curves and patch coverage.
