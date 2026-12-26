# SceneHarbour Flash4DGS-inspired independent implementation (RDNA 3.5)

This is an **experimental, independently written implementation from the published mathematical description**, not the original authors' code, checkpoints, or a drop-in reproduction. No Flash4DGS source or weights were fetched, copied or run. The project uses the published equations and the existing licensed ROCm/PyTorch/rocPRIM tooling. A formal legal clean-room separation, patent review and downstream dependency license audit have not been performed. Do not treat this as a commercial clearance.

## Contents

- reconstruct.py: calibrated synthetic multi-view temporal dataset, image-only visual-hull initialization, explicitly conditioned 4D Gaussians, FP32 differentiable reference rasterizer, 4DSH prefix activation with disjoint probe/check/audit samples (equations 1–8), compact prefix NPZ export and reload check. A second objective with foreground emphasis is experimental.
- rdna_inference.hip (v2): HIP direct and GPU-binned inference; rdna_inference_opt.hip (v3): time culling and polynomial SH; rdna_inference_radix.hip (v4): packed exact tile/depth/id keys, rocPRIM sort, no index gather; rdna_inference_multitile.hip (v5): 32x32 tile / four pixels per thread. gcnArchName gfx1151. Kernels use installed HIP runtime and the Torch stream; no CPU raster fallback.
- benchmark_rdna.py, stress_rdna.py, packed_rdna.py, multitile_test.py, profile_rdna.py: measured training-model and scalable synthetic inference benchmarks. Separate synthetic stress frame count from training model size.
- npu_select.py: original fixed INT8 QDQ image-descriptor network and per-camera temporal redundancy selection, AMD XDNA2 VitisAI EP. The paper prunes Gaussians and controls appearance capacity; input-frame pruning is **an additional experiment**, not claimed to reproduce a paper method. Image selection is optional and defaults off.
- pipeline_overlap.py: simultaneous GPU/NPU vs sequential checks; numerical_regression.py: all prefix bands, exact zero-point probing, holdout accept/reject and HIP parity.
- make_demo.py: independent reference/novel-view video, no sound. outputs/ contains models, metrics, evidence and demo.

## Local setup

MS-S1 Max Windows 11, AMD Radeon 8060S gfx1151, Ryzen AI Max+ 395. Existing base environment: %USERPROFILE%\miniforge3\python.exe with PyTorch 2.13.0a0 ROCm 7.14, numpy, Pillow. Existing Ryzen AI 1.8.0 Python environment has ONNX 1.23 and ORT 1.27 VitisAI EP. No GPU/NPU system driver, power/BIOS, or shared dependencies changed.

The native Windows ABI is a HIP DLL and the Python interface deliberately rejects a missing ROCm GPU. Run in PowerShell under this project directory:

    $gpu = "$HOME\\miniforge3\\python.exe"
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_inference.hip -o rdna_inference_v2.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_inference_opt.hip -o rdna_inference_v3.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_inference_radix.hip -o rdna_inference_v4.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_inference_multitile.hip -o rdna_inference_v5.dll
    & $gpu numerical_regression.py
    & $gpu reconstruct.py --res 96 --points 384 --steps 600 --geom-lr .003 --color-lr .006 --radius .015 --grow-start 60 --grow-every 20 --compare --uniform-progressive --name tuned_full
    & $gpu stress_rdna.py --counts 10000 100000 600000 --frames 6
    & $gpu packed_rdna.py
    & $gpu multitile_test.py
    & $gpu profile_rdna.py
    & $gpu make_demo.py

NPU: use the existing ryzen-ai-1.8.0 environment (do not make it the GPU Python). In a separate PowerShell process:

    $npuEnv = "$HOME\\miniforge3\\envs\\ryzen-ai-1.8.0"
    $env:PATH="$npuEnv;$npuEnv\\Library\\bin;$npuEnv\\Scripts;"+$env:PATH
    & "$npuEnv\\python.exe" npu_select.py --data data_96/views.npz --tag extended --repeat 5 --batch 1
    # In a clean shell using the base GPU Python:
    & "$HOME\\miniforge3\\python.exe" pipeline_overlap.py
    & "$HOME\\miniforge3\\python.exe" pipeline_overlap.py --training --frames 240 --repeat 170

The script uses the ORT profile to **require VitisAIExecutionProvider nodes**, not just a device name. CPU fallback is allowed for boundary conversion but not accepted as evidence of NPU inference. Batch 8 currently fails numerical parity and is disabled by the quality gate. Only batch 1 accepted. No raw user images or private training data are uploaded. Synthetic frames are created independently by a ray/sphere renderer, not from the fitted Gaussian renderer.

## Model format

NPZ is an independent format, not standard 3DGS PLY, Flash4DGS CPS, or a production exchange format. Arrays are mu[N,3], mt[N,1], vel[N,3], ls[N,3] (log diag of conditional Cholesky), off[N,3] (lower off-diag), lt[N,1] (log time sigma), opacity[N,1] (logit), levels[N], offsets[N+1], coefficients[sum(activeRows),3]. Joint 4D covariance is parameterized by conditional 3D covariance plus regression slope and time variance, yielding a positive-definite joint covariance. The five ordered bands use 1,4,9,16,32,48 prefix rows. Packed kernel keys support up to 2^20 primitives and 8192 tiles, and pair count max 32M. The HIP renderer requires scene dimensions and calibrated camera. Use load_model() in benchmark_rdna.py or make_demo.py for reload and render.

## Scope and next steps

Dense PyTorch training still allocates N x H x W tensors, so the 600k/1352x1014 result is an untrained stress proxy, **not a full N3DV training reproduction**. No author code run, no RTX 4090 on this machine, no VR180 actual footage, no photorealistic claim. NPU consumes shared UMA bandwidth, has overhead, and does not transparently accelerate irregular differentiable rasterization/backprop. Keep exact float rendering and temporal consistency gates on GPU; use CPU/NPU feature inference only on independent preprocessing batches and retain all views unless a held-out quality threshold passes. Need a real multi-camera licensed dataset, scalable tile-local backward gradient accumulation, densification/pruning strategy, validation of actual input image coverage and comparable 4090 benchmark before adoption.

References: [Flash4DGS paper](https://arxiv.org/html/2612.30011v1), [original software license](https://github.com/BinCVER/Flash4DGS/blob/main/LICENSE.md), [AMD Ryzen AI Max+ 395](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-max-plus-395.html), [AMD NPU model deployment](https://ryzenai.docs.amd.com/en/1.8/modelrun.html), [NVIDIA Ada architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf).


History note: the initial through Stage 2 commits were reconstructed from archived sources; no original Git repository existed. Published metrics are redacted of local paths and device identifiers. All dependencies and datasets are obtained separately.
