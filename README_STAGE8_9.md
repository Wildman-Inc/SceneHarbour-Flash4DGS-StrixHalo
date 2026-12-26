# Stage 8–9 — generalization and compactness experiments

Noncommercial research. No source images, official weights, or self-trained checkpoints are distributed. All models descended from the independent Stage 4 initialization.

```powershell
python -u stage8_supervisor.py
# After Stage 8 completes and its train-only gate passes:
python -u stage9_compact.py --source stage8_coverage_2500
```

Stage 8 uses 2,500 alternating 512/768-pixel train patches with a coarse 128-pixel visit histogram from Stages 4–7, selecting among 12 candidates per camera for lower prior coverage. Adam is reinitialized on the Stage 7 train-selected checkpoint. The new loss is 0.65 L1 + 0.2 DSSIM + 0.6 MSE, with geometry and time parameters still optimized. The train-only 40-frame PSNR increased from 32.1665 to 32.7054, but **held-out cam00 regressed** from 32.6836 to 32.5006 dB. Retain Stage 7 as the previously measured highest held-out PSNR, not as a new tuning input. Stage 8's GPU FPS was 320.69; synchronous E2E 304.25. No claim of improved novel-view quality.

Stage 9 tests 15 independent model compaction options on the train-selected Stage 8 model, with a -0.05 dB train-side quality gate. Two SH truncation variants passed but ran slower; every point-pruning option failed quality, including the 5% drop. Ten renderer variants use train cam01 motion timestamps, parity against baseline, and four full timing passes; the original 128 bins/mode -1 remained best. Six alternate compose modes failed parity. Repeat throughput difference of original against itself was +1.13%, below the 2% acceptance gate. **No faster compacted model or renderer was accepted** and no new held-out evaluation occurred for Stage 9.

Profiling suggests projection and composition dominate (about 1.25 ms and 1.17-1.21 ms on Stage 8 cam01), but event timing recorded invalid negative scan intervals and host readback overlaps GPU work. Treat the component numbers as diagnostic estimates, not additive timings or a proven bottleneck. Train-side Stage 6 and 7 controls and the rejected options are in [Stage 9 aggregate](reports/evidence/stage9/summary.json).

See [Japanese results](RESULTS_STAGE8_9_JA.md), [Stage 8 aggregate](reports/evidence/stage8/), and the [Stage 7 recipe](README_STAGE7.md).
