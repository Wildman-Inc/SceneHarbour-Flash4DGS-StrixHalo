# Stage 11 — model diagnostics and ray-contribution compaction

Reproduce locally using the prior Stage 6/7/8 checkpoints and the independently decoded, numeric-only official checkpoint (comparison only). This is not training using official weights. Run from the research workspace with prior dependencies, training data and HIP libraries prepared as documented in Stage 4–10:

```powershell
python -u stage11_model_diagnostics.py
python -u stage11_ray_compaction.py --steps 800
```

The first reports aggregate distribution and common-camera sort workload; the second audits alpha gradients against Torch autodiff and evaluates a sampled visibility-contribution pruning ranking on the independent Stage 6 model. The 0.4 dB / +4% train-side gate was not met, so the 800-step refit and held-out test did not run. The alpha-gradient fix passes synthetic tests; its effect on trained-model quality is unverified. See [Japanese report](RESULTS_STAGE11_JA.md) and [aggregate evidence](reports/evidence/stage11/). The official checkpoint, dataset, weights, or individual point scores are not included.
