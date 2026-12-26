# Stage 7 — independent spatiotemporal densification

Noncommercial research only. The input is the independently trained Stage 6 final train-selected state; no official weights, raw frames or derived checkpoints are distributed or used as teacher weights.

```powershell
python -u stage7_supervisor.py
```

The supervisor starts one trainer, records its PID, waits for it to exit, and only then runs the separate final evaluator if the fixed internal train-side 40-frame validation improves by at least 0.05 dB. The run uses 3,000 steps with alternating native 512/768 patches and four cameras. At step 301, temporal-gradient-ranked dynamic Gaussians are split (40,000 points): time centers shift by +/-0.35 sigma, spatial means shift by the existing conditional velocity, temporal support shrinks, and opacity is approximately apportioned. Step 901 splits 50,000 Gaussians by spatial gradient/scale. Total 430,000 points, hard cap 450,000. Validation retains the best checkpoint (step 2900), and the held-out camera is never accessed by the trainer.

At 1352×1014 on all 300 held-out cam00 frames: 32.6836 dB, 324.80 GPU FPS, 310.53 synchronous E2E FPS. A small quality gain (+0.0825 dB) over Stage 6 at a throughput penalty; 1.4462 dB remains to the independently rendered official checkpoint. The growth strategy has diminishing returns; do not claim equal quality or speed. Exact indexed parity remains zero difference over 300 frames.

[Aggregate evidence](reports/evidence/stage7/) and [Stage 6 prerequisites](README_STAGE6.md).
