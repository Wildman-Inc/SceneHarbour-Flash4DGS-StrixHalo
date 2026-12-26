# Stage 6 — train-only fine-tuning of independent Stage 5

Noncommercial research only. Source footage, official weights, derived checkpoints and preview images remain local. Continue from the independent Stage 5 final optimizer and model state, which was the best checkpoint selected by internal train-camera validation.

```powershell
python -u stage6_finetune.py
# Run only after the training process exits and the train-only improvement gate passes:
python -u stage4_evaluate.py --name stage6_finetune_2k
```

The published trainer separates training and evaluation to avoid the evaluator waiting for the parent trainer while its parent waits for the evaluator. The measured training completed; the evaluation was subsequently restarted after the training process exited, with the same selected checkpoint. No changes to the trained model or evaluation protocol were made.

The schedule alternates four 512- and 768-pixel native-resolution patch observations per step, retains optimizer state, halves Stage 5 base learning rates and trains for 2,000 steps. Fixed 40 train-side frames select the checkpoint, and the +0.05 dB gate at step 500 passed. No official model weights are used in training. cam00 is reserved for final evaluation.

At 1352 x 1014, all 300 cam00 frames: 32.6011 dB / 365.45 GPU FPS / 343.61 synchronous E2E FPS, a gain of 0.1619 dB over Stage 5. The remaining gap to independently rendering official weights is 1.5288 dB. Still below the 500 FPS target; no matched-quality performance claim.

[Aggregate evidence](reports/evidence/stage6/). See [Stage 5](README_STAGE5.md) for prerequisites and previous metrics.
