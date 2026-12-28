# Stage 14 inference pilot

**Scope:** Local noncommercial Flash4DGS CPS numeric model interoperability benchmark on MS-S1 Max (gfx1151). No author CUDA source integrated; no author dataset/checkpoints/individual renders redistributed. Stage 13 stays untouched.

## Upstream design provenance

- Flash4DGS main commit `f7fb06749a4bed65e61614422fa6e565e253f08f`, Apache-2.0 repository: https://github.com/BinCVER/Flash4DGS/tree/f7fb06749a4bed65e61614422fa6e565e253f08f.
- The author's `rasterizer/README.md` documents its blending core origins (InstantGS `e2a14b9`, Apache-2.0), wave/block-aggregated preprocessor pair reservations and 16×8 blending over 16×16 pair-generation tiles. In our independently implemented HIP design we keep the earlier exact FP32 renderer's projection, conic and inclusion predicate, and add a wave32 reservation, optional compact tile-hit mask, complete lexicographic 64-bit sorting, and FP32 split/early-out blend. No upstream source code is copied or compiled. No change to checkpoint/model/data rights.
- The author's FP16 blend, depth compression/tie recovery, training backward and adaptive buffer strategy are separable. This pilot does not port its FP16 approximation or CUDA PTX. A padded-capacity mode fills all unused slots with a sentinel and sequences sorting/composition before synchronizing the exact output count; overflow invalidates the draw and triggers a safe reallocation and single retry. Non-padded mode sorts only the actual count. Pair counts over 32M reject.

## Build

Run CPU-only generator from public repository (it inserts the new code into a separate file derived from Wildman's own indexed renderer).

```powershell
python stage14_inference_generate.py
python stage14_inference_cpu_contract.py
hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_stage14_inference.hip -o "..\SceneHarbour-Flash4DGS-Clean\rdna_stage14_inference.dll"
```

The numeric official CPS NPZ and existing references must already be present in the local NC research directory, as documented in README_OFFICIAL_CPS.md. Do not fetch/load pickle files. Copy the new benchmark script only to the local research directory and run with no concurrent GPU workload:

```powershell
python -u stage14_inference_bench.py --tie-only
python -u stage14_inference_bench.py --scene both
```

Variants emit=-1 (proven stable prefix), 0/1 (fused projection + wave reservation, AABB sentinel or small compact bitmask), 2/3 (project separate, wave emission), 4–7 (respectively 0–3 plus padded capacity), compose modes 0 existing exact FP32; 1 16×16 early termination; 2/3 16×8 split with 128/64-chunk shared loads; 4 16×16 split chunks, 5–8 exact 2/4-pixel wave microtiles with conservative AABB culling and direct FP32 conic evaluation.

## Quality and timing contract

257 synthetic Gaussians with the same positive depth, varying colors and noncommutative blend, crossing wave/block boundaries; force pair buffer overflow and retry; sorted valid key IDs must match deterministic prefix reference on all repetitions. CPU contract randomizes wave scheduling.
- Use the same saved official v1.0 numeric checkpoints and exact 1352×1014 cam00 timestamps 0..299/299 as Stage 13.
- Short sweep selects per scene only from identical valid sorted key and per-frame max RGB delta <0.5/255, max RMSE <1e-4. Compare all 300 fixed frames vs reference including mean float PSNR, then all 300 moving camera frames vs reference using smooth interpolation within observed camera baselines, no GT claim for moving trajectory.
- Synchronized 4×289 plain wall-clock measurements, discarding first 11 frames of each pass, one second GPU warm-up outside each timing pass. Repeat four passes for GPU-event span and event-wall measurement; baseline/candidate run order alternates each pass. Report p95 latencies separately. No pre-rendered image caches, no quality lowering. Disk, setup, image transfer and display excluded; moving camera tensor payloads prepared before timing so camera upload is excluded and camera motion per-frame is included in projection math.
- If no improvement survives parity and synchronized timing, keep Stage 13 as production candidate. If GPU event and E2E differ, report separately. Never compare raw GPU-event FPS against author's synchronized 4090 as an equivalent result.
## Independent training output (Stage14 D)

After the train-only checkpoint selection and 7,000-step full run, use `stage14_inference_D_paired.py` in the local research directory (with the released DLL selected, no `STAGE14_DLL` override). It evaluates the existing qualified `wave6_c1` mode against the indexed engine at exactly the same trained model; 300 fixed test frames + 300 moving frames and 4×289 measurements, reversed initial ordering. As above, report held-out PSNR only on cam00, and do not infer moving-view PSNR from image parity. The program reads only the existing local selected D model and numeric camera/data inputs; no checkpoint/data redistribution.

```powershell
python -u stage14_inference_D_paired.py
```

Separate experimental compose modes 9–12 were screened after training but none satisfied both bit-exact and repeatable synchronized improvement gates. They are not included in this source or defaults. See the results for the repeated, released `wave6_c1` comparison.

**Source hash note:** Aggregate reports preserve measured worktree source hashes and additionally record the LF-normalized published source hashes (line endings and trailing blank lines only).
