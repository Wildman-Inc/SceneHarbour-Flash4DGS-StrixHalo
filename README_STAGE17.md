# Stage17: bounded appearance-only refinement from Stage15
Stage16 SO(4) trial was not adopted. Stage17 tests a conservative way to close the 0.121dB quality gap to34dB without repeating high-density growth or reducing render throughput. Base is the preserved Stage15 final step7000 model and optimizer state, 795611 Gaussians, 1352×1014. All geometry, temporal distribution, alpha, topology and SH prefix lengths/offsets are frozen. Only existing SH coefficient colors update; exact np.array_equal checks against base for all frozen fields in every saved model. Inactive SH rows and moments must be zero for compact appearance-state checkpointing. No new SH bands.

- Two 500-step independent arms, same deterministic four full-resolution train observations each iteration, same existing 40 reserved training-camera validation observations, no cam00 access. Both load exact Stage15 final Adam state and mean-zero learned gain. A freezes full learned gain; B freezes half strength toward gain-free raw output. DC LR .00025 and rest .000025, one-tenth Stage15 nominal, same Gaussian11 SSIM photometric loss and dense-global Adam. Continue model group step from6999 (Stage15 skips parameter update at7000), SH rest counter from saved state.
- Predeclared selection: exact step500 max raw training-validation PSNR, minimum +.03dB vs Stage15 raw baseline. If no improvement, reject stage without heldout access. Otherwise extend winner by another 500 steps and compare exact step1000 vs500 on same train validation; retain higher. At most 1500 additional optimization steps across arms. Selected model alone evaluated once against all300 cam00 frames, same indexed speed protocol plus fixed Stage14 wave6/c1 exact RGB/key parity and paired timing. Keep Stage15 unchanged. Adoption requires heldout RGB float quality >=Stage15 and acceptable throughput, ideally34dB and500 synchronized FPS, not a gain-adjusted or per-channel metric.

Reproduction: local Stage15 final checkpoint and required previous native HIP DLLs must be present; run python stage17_supervisor.py. Never execute competing GPU jobs. No raw data/model/checkpoint files are version-controlled; only sanitized aggregate results.

## Completed fixed-geometry Stage17 result
| Arm | Raw train validation dB | Gain-adjusted dB |
|---|---:|---:|
| Stage15 unchanged | 31.794801 | 36.131959 |
| A full fixed gain500 |31.849107|36.230567|
| B half fixed gain500 |32.182151|35.955984|
| Selected B half-gain1000 |32.307844|35.886602|

A and B passed train-only +.03dB gate; B won exact step500, and step1000 improved raw further. All three 500-step segments completed, totaling1500 additional steps and ~375s of timed segments. The selected half-gain1000 checkpoint alone evaluated once on all300 cam00 frames.

| Model | Held-out RGB float PSNR dB | Rounded RGB8 dB | GPU FPS | Synchronized E2E FPS |
|---|---:|---:|---:|---:|
| Stage15 |33.878974|33.865300|517.165|482.926|
| Stage17 selected |33.741520|33.728312|525.471|492.505|

Stage17 **rejected**: despite +0.513043dB raw train validation, held-out RGB float declined0.137455dB. The exposure correction residual seems not to generalize; this is empirical, not proof of a universal gain policy. No candidate selected/tuned using heldout, and A is not retrospectively evaluated. Same point count795611, geometry/opacity/time/SH levels/offsets/static bit-identical to Stage15. Median pairs627392, unchanged. GPU speed+1.61%, sync+1.98%; timing variation possible at same fixed workload. Sentinel/indexed parity and released Stage14 wave6/c1 exact RGB/keys/counts all300 bit-identical. Paired synchronous baseline449.412→453.998 (+1.02%), event GPU466.036→434.971 (−6.67%): no universal improvement. Both sync speed and PSNR targets remain unmet. Stage15 original remains preferred and protected.

Sanitized aggregate reports/stage17_training_summary.json; local model and appearance optimizer checkpoint retained for research, not published.
