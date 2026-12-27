# Stage 12 — adaptive per-point SH and static surface refinement

Independent Stage 6 model warm-start. Projected-ray DC gradient estimates per-sample visibility and squared RGB residual for possible SH prefixes. Select the smallest rate under train-side PSNR limits at steps 0, 301, 801 and 1301. A weak local static-neighborhood PCA prior regularizes normal thickness. At step 501, merge spatially overlapping, similarly colored/aligned static pairs with a first/second-moment approximation and validate the proposals; refit the chosen topology. No author checkpoint, cam00, or model data are used by the trainer. The inherited exact-alpha-gradient implementation is from Stage 11.

```powershell
python -u stage12_adaptive_sh_static.py --steps 1600
```

Training-side controls: 40 fixed camera/time validation pairs and cam01 playback (4 passes, first 11 frames discarded in each). Final quality gate ≥baseline +0.05 dB; speed gate ≥baseline −0.05 dB and +4% GPU FPS. Neither passed, so no new held-out evaluation and no cam00-based selection. Final candidate reduced mean total coefficient rows from 29.52 to 8.10 and 340k points to 320k, training-side GPU throughput 380.43→477.05 FPS (+25.4%) with −0.0811 dB. This is an experimental trade-off, not a new accepted production model or an official-checkpoint comparison. See [Japanese report](RESULTS_STAGE12_JA.md) and [aggregate evidence](reports/evidence/stage12/summary.json). No noncommercial data, individual scores, or weights distributed.
