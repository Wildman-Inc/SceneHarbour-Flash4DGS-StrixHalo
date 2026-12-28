# Stage18: contribution-aware and spatio-temporally guarded fixed-budget refinement

Research references (independent mathematical implementation; no upstream paper/code copied): [Fast4DGS](https://arxiv.org/html/2612.21437v1), Eq18–22 and contribution-aware density control; [Prog4DGS](https://arxiv.org/html/2612.33815v1), Eq10–12 and stochastic level distillation; [FORA](https://arxiv.org/html/2612.41130v1), redundancy release test; [Compact and Unified Feed-Forward 4DGS](https://arxiv.org/html/2612.40687v1), error-guided allocation. We adapt concepts to independently trained Stage15 on AMD RDNA3.5, not claim exact reproduction of these methods or their CUDA/feed-forward systems. Neural3DV research data and all derived models stay local/noncommercial.

## Scoring and fixed-budget policy
- Clone final Stage15 7000-step model + optimizer, 795611 points. No growth beyond this budget. 64 deterministic training observations across all20 train cameras and eight temporal strata, disjoint 40 pre-existing reserved validation pairs and16 separately sampled donor-audit pairs. Score and audit observations are excluded from later random refit draws. Never cam00 until final model selection.
- Existing exact native raster replay accumulates actual alpha-compositing Tα (not projected coverage proxy), total full-view contribution mass and squared weights, tile-selected error mass: top25% 16×16 tiles by mean squared RGB error, multiplied by mean actual compositing contribution per tile (actual valid-pixel count at partial edges). Mean RGB channel convention differs by constant1/3 from squared vector norm. Accumulate sums across 64 observations; Eq22 mean differs only by common factor1/64, so ranking normalization is identical. No per-Gaussian visibility denominator. Target / exp(fixed gain) puts score in raw rendering coordinates. Actual gain-adjusted photometric L1+SSIM gradients measured separately.
- Prog4DGS-inspired spatial/time center and projected-screen gradients normalized by separate 95th percentile per class; pseudo-static class = temporal sigma >=.06 and trajectory displacement <=.02 across 2.45sigma. Dynamic rank uses normalized spatial+time gradients; static rank screen gradient only; multiply by sqrt visible-view frequency, sqrt average pixel radius and sqrt average temporal opacity. Combine low full-view mass, low error mass and low gradient importance with approximate pair-cost weighting. High-error mass × screen gradient × importance ranks recipients. No claim our proxy-static classification matches paper decomposition.
- 379214 never observed in 64 samples are protected (sparse visibility is not redundancy). Protect short <2/299 temporal support, <2 observed views, and weaker bins6/7 with <90% median observed population. Protected counterpart veto: 4D neighbor must cover donor observed temporal bins and time interval, compatible motion/position/appearance/opacity, equal or greater full-view mass, same class. One donor per local 4D voxel; retained counterpart locked against mutual deletion. Score and temporal pruning selection remain train-only.
- Plan 1%/2% prune, 0.75% same-count donor→recipient reallocation vs opacity/raw projected gradient matched control. Every proposed full set originally failed local donor veto despite tiny mean error. Independent audit on 16 observations uses global mean MAE increase <=5e−5 and max local 16×16 tile mean delta <=.005. Inspired by FORA but different spatial granularity. To recover safe plans, remove only donors whose original projected footprints intersect failing tiles (no threshold relaxation), rerender actual retained set, and retest exact truncated set in refit. 1%7956→7953, 2%15912→15885; neutral/control matched5952 each (0.748%). Final max tile errors .00240/.00350/.00240/.00452 respectively.
- In budget-neutral arm, low-contribution donor removed and high-residual recipient cloned/split with geometric separation, shared opacity via 1−sqrt(1−alpha), narrower oversized spatial supports and symmetric temporal split for suitable short supports. Modified parent geometry moments cleared, new point optimizer moments and counters verified zero; no point-budget increase.
- All candidate arms compare same four observations/step and low fixed LR, original fixed camera gain (Stage17 gain reduction harmed heldout), 250 steps (no topology growth beyond initial). Separate no-topology refit and opacity/gradient control. If no topology arm passes train quality/speed gate, limited GT +0.2 frozen self-teacher variant (Prog4DGS-inspired, not full layered compression). Selection: +.02dB raw reserved train validation, median pair and p95 active <=1.005× baseline, every occupied time-bin raw score no worse than -.15dB; original exact raw ranking amended transparently before heldout after nearly tied train-only prune results: take candidates within .005dB of best raw, minimize p95 pairs, then median pairs, p95 active, point count, then higher raw. This explicitly targets quality-speed equivalence instead of selecting negligible raw differences. Single final selected-model cam00 300 pass + known exact Stage14 renderer parity; no holdout-driven hyperparameter tuning.

## Reproduction
Build previous Stage15 native DLLs plus new stage18_contribution.dll (see stage18_contribution.md). Rights-cleared local Stage15 final checkpoint, models and data required. Run sequentially, no overlapping GPU tasks.

    python stage18_contribution_gate.py
    python stage18_score.py --mode score
    python stage18_score.py --mode plan
    python stage18_local_veto.py
    python stage18_supervisor.py

The supervisor supports completed original audit/refit reuse; all historical failures retained. No source data or model weights in Git.

## Completed experiment and selection
All original full donor sets rejected by local veto; filtered sets then passed actual independent rerender. N stays within795611. Source metric gate passes exact native replay support, visibility and RGB on four synthetic scenes including depth ties/partial edge tiles, early termination, cross-shared chunk and empty pairs. Real training view camera index0/frame150: 86,444 candidates,71,902 drawn,495,944 valid tile pairs; sum Tα mass conservation relative error5.41e−9. Score 64 observations took8.33s; median screened donor mass2.29e−7 compared to eligible median5.61e−6. No unobserved point was pruned merely for missing samples.

| Arm (250 steps) | Final raw train PSNR dB | Median train sort pairs | Points | Train gate |
|---|---:|---:|---:|---|
| Stage15 unchanged |31.794801|765530|795611|baseline|
| No-topology low-LR control |31.881403|764814|795611|comparison only|
| Filtered 1% contribution prune |31.881342|762842|787658|pass|
| Filtered 2% contribution prune |31.880915|760654|779726|pass, selected|
| Filtered contribution neutral reallocation |31.707786|822505|795611|reject|
| Filtered opacity/gradient neutral reallocation |31.736329|804470|795611|reject|
| GT+0.2 frozen Stage15 teacher, no topology |31.846265|765382|795611|pass, lower raw|

2% and 1% differ by only0.000427dB raw validation; within the explicitly amended .005dB Pareto band, select 2% due p95 pairs771276 vs773927 and p95 active166604 vs169066, smaller N. Its median pairs fall0.637%, median active159954→158274, p95 active171291→166604 (−2.74%). Worst occupied validation time-bin delta−.02942dB passes -.15 threshold. Low-LR control alone improves train quality similarly; separate control not evaluated on holdout, so the final heldout quality improvement cannot be attributed solely to pruning.

## Final held-out quality and inference
One selected model evaluated all300 cam00 frames at1352×1014, 4×289 timed frames.

| Model | RGB float PSNR dB | RGB8 round PSNR dB | GPU stream FPS | Synchronous E2E FPS | Points |
|---|---:|---:|---:|---:|---:|
| Stage15 |33.878974|33.865300|517.165|482.926|795611|
| Stage18 selected |**34.027903**|**34.013775**|**524.607**|**488.942**|**779726**|

Stage18 improves quality by +0.148929dB, GPU FPS +1.44%, synchronous FPS +1.25%, removes15,885 points (−1.997%). Both RGB float and RGB8 exceed34dB and GPU stream exceeds500FPS. **Synchronous end-to-end remains below500FPS**. Median heldout pairs627392→626041. Indexed vs full sentinel RGB bit-exact all300, and published Stage14 wave6/c1 all300 valid sorted IDs/depth keys/counts and RGB bit-exact. Interleaved paired sync449.506→455.685 FPS (+1.37%); event GPU462.440→439.076, so not universal speed gain. Baseline historical-comparable 4×289 stream and sync timing separate. All timing excludes disk/video decode/display; the target comparison uses actual rendered frames.

Stage18 qualifies as preferred trained quality-speed model; preserve Stage15, Stage16 and Stage17. No cam00 used to tune topology, refit or selection; no additional non-selected models evaluated. Source data/model weights remain local, only independent source and sanitized metrics versioned. Reports/stage18_training_summary.json contains full intermediate audits, normalized metrics, gates and final results.
