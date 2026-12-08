# SCALE: Correcting Scale Drift with Contamination-Agnostic Loop Closure in Geometric Foundation-Model SLAM

**AAAI 2027**

[Chungjae Choe](https://github.com/cjchoe-kr), [Jungho Lee](https://jho-yonsei.github.io/), Seokjun Lee, NakMyoung Sung, Changick Kim

[![Project Page](https://img.shields.io/badge/Project-Page-1f3a93)](https://cjchoe-kr.github.io/SCALE)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b)](https://arxiv.org/pdf/2612.14392)
[![arXiv](https://img.shields.io/badge/arXiv-2612.14392-b31b1b)](https://arxiv.org/abs/2612.14392)

SCALE is a training-free back-end for chunk-based SLAM on a frozen geometric foundation model (Pi3, VGGT, VGGT-Omega). A false loop is wrong about *where* but nearly right about *how big*, so SCALE corrects scale drift in closed form from every loop candidate, then corrects pose from the candidates that agree with the corrected scale.

![SCALE pipeline](assets/pipeline.png)

## Installation

Python 3.12 and a CUDA GPU.

```bash
python -m venv .venv && source .venv/bin/activate
# 1) PyTorch matched to your CUDA (example: CUDA 12.8)
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
# 2) the rest
pip install -r requirements.txt
pip install -e .
```

The Sim(3) pose-graph solver runs in pure Python by default, so nothing needs to be compiled.

## Weights

SCALE adds no trained weights. Only the frozen backbone is needed.

```bash
python tools/download_weights.py      # Pi3 -> ./weights/Pi3/model.safetensors
```

See [`docs/DOWNLOAD_WEIGHTS.md`](docs/DOWNLOAD_WEIGHTS.md) for VGGT and VGGT-Omega.

## Quick start

Run the scale stage and the pose stage on a precomputed loop dump. This needs no GPU, no images, and no weights:

```bash
python tools/demo_cascade.py \
    --dump demo/cascade/OpenLORIS/market1-1/loop_dump.npz \
    --gt   demo/cascade/OpenLORIS/market1-1/gt_pose_kitti.txt \
    --out  runs/cascade_demo
```

Seven dumps ship in `demo/cascade/`, one per benchmark. The full pipeline on images is described next.

## Reproducing the paper

Download the sequences as described in [`docs/DATASETS.md`](docs/DATASETS.md) and lay them out as `data/<dataset>/<seq>/images` with `gt_pose_kitti.txt`.

| Setting | Command |
|---|---|
| Indoor | `python run_slam.py --images data/openloris/corridor1-5/images --out runs/corridor1-5 --dataset indoor --gt data/openloris/corridor1-5/gt_pose_kitti.txt` |
| Outdoor | `python run_slam.py --images data/kitti/kitti_00/images --out runs/kitti_00 --dataset kitti --gt data/kitti/kitti_00/gt_pose_kitti.txt` |
| Other backbone | add `--backbone vggt` or `--backbone vggtomega` |

With `--gt`, `run_slam.py` reports ATE RMSE after Umeyama alignment on translation, the metric of the paper. More detail (pipeline modules, the cascade demo table, evaluation notes, repository layout) is in [`docs/DETAILS.md`](docs/DETAILS.md).

## Your own images

```bash
python run_slam.py --images path/to/my_seq/images --out runs/my_seq --dataset indoor
```

- `--images` is a folder of RGB frames (`.png` or `.jpg`) whose file names sort in time order.
- `--dataset` selects a preset: `indoor`, or `kitti` for wide driving images.
- Ground truth is optional. Without `--gt`, the run writes `camera_poses.txt` and skips the evaluation.
- The check on far-range loop candidates uses the camera intrinsics. Put a file `intrinsic.txt` with one line `fx fy cx cy` (in pixels of the image files) next to the `images` folder. Without it, the intrinsics of the preset are used (OpenLORIS for `indoor`, KITTI for `kitti`).

## Citation

```bibtex
@inproceedings{choe2027scale,
  title     = {SCALE: Correcting Scale Drift with Contamination-Agnostic Loop Closure
               in Geometric Foundation-Model SLAM},
  author    = {Choe, Chungjae and Lee, Jungho and Lee, Seokjun and
               Sung, NakMyoung and Kim, Changick},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

SCALE is built upon [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long), [Pi3](https://github.com/yyfz/Pi3), and [VGGT](https://github.com/facebookresearch/vggt), and follows the line of work of [SwiftVGGT](https://github.com/Jho-Yonsei/SwiftVGGT). We thank the authors for releasing their code. Code under `vendor/` keeps its original license (see `vendor/LICENSE.txt` and `vendor/ATTRIBUTION.md`).
