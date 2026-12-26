# Stage 2 run instructions

For the new RDNA3.5 modes on an existing ROCm Windows gfx1151 environment:

    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_inference_wave_fullsort.hip -o rdna_inference_v6a.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_inference_micro.hip -o rdna_inference_v7.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared rdna_inference_onesweep.hip -o rdna_inference_v8.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared -DALPHACUT=0.000001f rdna_inference_alpha.hip -o rdna_alpha_1em6.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared -DALPHACUT=0.00001f rdna_inference_alpha.hip -o rdna_alpha_1em5.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared -DALPHACUT=0.00005f rdna_inference_alpha.hip -o rdna_alpha_5em5.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared -DALPHACUT=0.0001f rdna_inference_alpha.hip -o rdna_alpha_1em4.dll
    hipcc -std=c++17 -O3 --offload-arch=gfx1151 -shared -DALPHACUT=0.0003f rdna_inference_alpha.hip -o rdna_alpha_3em4.dll
    python alpha_test.py

Only select a threshold after a data-specific image-quality audit. V8 is a conservative alternative. The smaller v5 renderer is sometimes faster on tiny images. Use an initial camera calibration and dataset-specific focal length. Never benchmark concurrently with training.

Sear Steak data is **not distributed in this package**. For noncommercial research use only, download the official sear_steak.zip from https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0, put it in research_data_neu3d/, and extract to research_data_neu3d/sear_steak/. Verify the archive contents before extraction. The project-local OpenCV dependency (not required for inference) is installed with:

    python -m pip install --no-deps --target vendor_cv opencv-python-headless
    python prepare_neu3d.py --res 112 --frames 60 --stride 5 --max-cam 12 --name sear_steak_pilot
    python dense_neu3d_init.py --name sear_steak_pilot
    python reconstruct.py --dataset research_data_neu3d/sear_steak_pilot/views_dense.npz --res 112 --points 6144 --steps 450 --geom-lr .0004 --color-lr .0015 --grow-start 350 --grow-every 100 --radius .005 --name neu3d_sear_steak_dense --sparse --sparse-chunk 8 --use-init-sigma --opacity-init 1.3 --temporal-sigma .50 --freeze-geometry 50 --keep-best --clamp-dc
    python benchmark_real.py neu3d_sear_steak_dense

The default densification camera-selection implementation was generalized after the measured pilot; to reproduce that exact run from scratch use the original 12 training cameras with indices [0,3,6,9] relative to the ordered training camera indices (not camera IDs). The pilot archive retains numerical results, not copyrighted/NC media. Parameters, lens crop, and image quality differ from paper. No author code or model was used.

Full scene procedure:
    python prepare_neu3d.py --res 112 --frames 300 --stride 5 --max-cam 20 --name sear_steak_full
    python dense_neu3d_init.py --name sear_steak_full --anchors 7 --grid 36 --cams 5
    python reconstruct.py --dataset research_data_neu3d/sear_steak_full/views_dense.npz --res 112 --points 12288 --steps 1200 --geom-lr .00008 --color-lr .001 --grow-start 900 --grow-every 150 --radius .004 --name neu3d_sear_steak_full --sparse --sparse-chunk 8 --use-init-sigma --opacity-init 1.3 --temporal-sigma .24 --freeze-geometry 100 --keep-best --clamp-dc --cover-all-views
    python benchmark_real.py neu3d_sear_steak_full sear_steak_full
    python render_neu3d_local.py neu3d_sear_steak_full sear_steak_full
    python make_neu3d_local_video.py neu3d_sear_steak_full sear_steak_full
