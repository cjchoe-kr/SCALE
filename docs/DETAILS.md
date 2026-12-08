# SCALE: details

Notes that the top-level README leaves out.

## Pipeline

| stage | module | what it does |
|---|---|---|
| 1. chunk forward | `scale_slam/pipeline.py` | the frozen backbone predicts per-frame geometry for overlapping frame chunks |
| 2. chunk alignment | `scale_slam/align` | consecutive chunks are aligned by robust Sim(3) on raw backbone points |
| 3. loop detection | `scale_slam/loop` | training-free descriptor; near-range candidates (similarity threshold) plus far-range candidates (descriptor rank and a SIFT essential-matrix check) |
| 4. back-end | `scale_slam/backend` | scale stage, then pose stage, on the loop dump |

The back-end has four steps:

1. Scale stage. Corrects per-chunk scale by closed-form least squares over all loop scale edges. It is always on and uses no per-edge verification.
2. Consistency gate. Keeps the loop edges whose translation misclosure against the scale-corrected chain is below a fixed multiple of the median.
3. Pose stage. Sim(3) pose-graph optimization over the edges that pass the gate.
4. Divergence check. If the optimized trajectory moves too far from the scale-corrected chain, the result is rejected and the scale-corrected chain is returned.

## Backbones

The frozen model that produces per-chunk geometry can be swapped without touching the rest of the pipeline.

```bash
python run_slam.py --images ... --out ... --dataset indoor                 # Pi3 (default)
python run_slam.py --images ... --out ... --dataset indoor --backbone vggt
python run_slam.py --images ... --out ... --dataset indoor --backbone vggtomega
```

| `--backbone` | model | weights | source |
|---|---|---|---|
| `pi3` | Pi3 | `./weights/Pi3/model.safetensors` | Hugging Face (downloaded by `tools/download_weights.py`) |
| `vggt` | VGGT | `./weights/model.pt` | official VGGT release |
| `vggtomega` | VGGT-Omega | `./weights/vggt_omega_1b_512.pt` | official VGGT-Omega release (gated) |

Loop detection always runs the Pi3 encoder, so the loop candidates are the same for every backbone. Pi3 weights are therefore required for every backbone.

VGGT-Omega is a third-party model and is not included here. Install it so that `import vggt_omega` works, or set `VGGT_OMEGA_ROOT`. See [`DOWNLOAD_WEIGHTS.md`](DOWNLOAD_WEIGHTS.md).

## Back-end demo (no GPU)

`tools/demo_cascade.py` runs the back-end on a precomputed loop dump. A dump holds the chunk chain before optimization and all detected loop edges of one full sequence. Seven dumps ship in `demo/cascade/<dataset>/<seq>/`, each with `loop_dump.npz` and `gt_pose_kitti.txt`.

```bash
python tools/demo_cascade.py \
    --dump demo/cascade/OpenLORIS/corridor1-5/loop_dump.npz \
    --gt   demo/cascade/OpenLORIS/corridor1-5/gt_pose_kitti.txt \
    --out  runs/cascade_demo
```

Expected output:

| dump | ATE (m), native → SCALE | pose stage |
|---|---|---|
| `OpenLORIS/market1-1` | 6.645 → 1.319 | accepted (138 of 168 edges pass the gate) |
| `KITTI/kitti_05` | 18.914 → 7.298 | accepted (31 of 32) |
| `Oxford_Spires/observatory_01` | 6.605 → 1.607 | accepted (119 of 121) |
| `M2DGR/hall_03` | 1.335 → 0.313 | accepted (98 of 99) |
| `TUM/fr3_long_office` | 0.126 → 0.066 | accepted (50 of 71) |
| `ScaRF-ORI/ori_r05` | 0.676 → 0.192 | accepted (32 of 32) |
| `OpenLORIS/corridor1-5` | 6.084 → 1.903 | rejected, scale-corrected chain returned |

`corridor1-5` is a low-texture corridor with 317 loop edges, many of them false. The divergence check rejects the pose-graph result there, and the output is the scale-corrected chain.

## Evaluation

- `run_slam.py --gt ...` prints ATE and RPE at the end of the run.
- The metric is ATE RMSE on translation after Umeyama alignment, the same as `evo_ape --pose_relation trans_part -as`.
- `camera_poses.txt` stores `s·R` rotation blocks, which are not orthonormal. Compare on the translation part only, not on the full pose.

To evaluate a saved trajectory:

```bash
python -m scale_slam.eval.ate runs/corridor1-5/camera_poses.txt \
    data/openloris/corridor1-5/gt_pose_kitti.txt
```

## Repository layout

```
run_slam.py       entry point (forward, loop detection, back-end)
scale_slam/
  pipeline.py     front-end driver over the vendored backbone
  align/          robust Sim(3) chunk alignment
  loop/           training-free loop detection
  backend/        scale stage, gate, pose stage, divergence check
  eval/           ATE and RPE
configs/          dataset configs (base, indoor, kitti)
vendor/           adapted VGGT-Long core and the Pi3 / VGGT backbones (see ATTRIBUTION.md)
tools/            weight download, dataset conversion, back-end demo
demo/cascade/     precomputed loop dumps for the demo
docs/             this file, dataset guide, weight guide
```
