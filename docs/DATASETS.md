# Datasets

The paper uses 77 sequences from 7 benchmarks. Only RGB images and ground-truth poses are used; IMU, LiDAR, and depth are ignored. This repository redistributes no images. Each dataset keeps its own license and access terms, and some require a request form.

## Common layout

Every sequence is converted to:

```
data/<dataset>/<seq>/
  images/000000.png, 000001.png, ...   RGB, 6-digit zero-padded, in time order
  gt_pose_kitti.txt                    one pose line per image
```

- `gt_pose_kitti.txt` is in KITTI style: one row per image, 12 floats, the first three rows of the 4x4 camera-to-world matrix in row-major order (`r11 r12 r13 tx  r21 r22 r23 ty  r31 r32 r33 tz`).
- Line `i` belongs to `images/<i>.png`. Ground truth is interpolated to each image timestamp (linear for position, SLERP for rotation). Images outside the ground-truth time span are dropped.

## Conversion

`tools/convert_to_converted.py` has three modes:

| mode | raw input | used for |
|---|---|---|
| `tum` | `color/*.png` (or `rgb/*.png`) named by timestamp, and `groundtruth.txt` in TUM format (`t px py pz qx qy qz qw`) | OpenLORIS, TUM RGB-D, M2DGR, ScaRF-ORI, Oxford Spires |
| `euroc` | `cam0/data/<ns>.png` and `state_groundtruth_estimate0/data.csv` (quaternion with scalar first) | EuRoC MAV |
| `kitti` | `image_2/*.png` and `poses/XX.txt` | KITTI odometry |

## Benchmarks

### OpenLORIS-Scene (22 sequences)

- Source: https://lifelong-robotic-vision.github.io/dataset/scene.html (request form). Tools: https://github.com/lifelong-robotic-vision/OpenLORIS-Scene
- Raw format: PNG images in `color/` named by timestamp, and a TUM `groundtruth.txt`. Convert with `tum`.

| scene | sequences |
|---|---|
| market | `market1-1`, `market1-2`, `market1-3` |
| corridor | `corridor1-1` to `corridor1-5` |
| home | `home1-1` to `home1-5` |
| office | `office1-1` to `office1-7` |
| cafe | `cafe1-1`, `cafe1-2` |

### EuRoC MAV (11 sequences)

- Source: https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets
- Raw format: `mav0/cam0/data/<ns>.png` (grayscale) and `state_groundtruth_estimate0/data.csv`. Convert with `euroc`.
- Sequences: `MH_01` to `MH_05`, `V1_01`, `V1_02`, `V1_03`, `V2_01`, `V2_02`, `V2_03`.

### TUM RGB-D (10 sequences)

- Source: https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download
- Raw format: one `.tgz` per sequence with `rgb/*.png` and `groundtruth.txt`. Convert with `tum`.

| name used here | official name |
|---|---|
| `tum_fr1_desk`, `tum_fr1_desk2`, `tum_fr1_floor`, `tum_fr1_room` | freiburg1_desk, _desk2, _floor, _room |
| `tum_fr2_desk`, `tum_fr2_pioneer_360`, `tum_fr2_pioneer_slam3` | freiburg2_desk, _pioneer_360, _pioneer_slam3 |
| `tum_fr3_long_office` | freiburg3_long_office_household |
| `tum_pioneer_slam`, `tum_pioneer_slam2` | freiburg2_pioneer_slam, _slam2 |

### ScaRF-ORI (5 sequences)

- Code: https://github.com/ori-drs/ScaRF-SLAM
- Data: https://drive.google.com/drive/folders/1yYc3ctsetFZquQLp0JlV6gAeFr_35No8
- Raw format: fisheye JPEG frames and ground-truth poses. Save the frames as PNG files named by timestamp, then convert with `tum`.
- Sequences: `scarf_ori_r01` to `scarf_ori_r05`.

### M2DGR (11 sequences)

- Source: https://github.com/SJTU-ViSYS/M2DGR (one rosbag and one TUM `.txt` per sequence)
- Decode `/camera/left/image_raw/compressed` (15 Hz) to PNG, then convert with `tum`. The camera and ground-truth clocks differ, so pair them by timestamp, not by index.
- Large downloads from the SharePoint links can end early without an error. Check each rosbag with `rosbag info` before use.
- Sequences: `hall_01`, `hall_02`, `hall_03`, `room_01`, `room_02`, `gate_01`, `gate_02`, `gate_03`, `door_01`, `street_01`, `street_02`.

### KITTI odometry (11 sequences)

- Source: https://www.cvlibs.net/datasets/kitti/eval_odometry.php
- Download `data_odometry_color.zip` (left colour camera, `image_2/`) and `data_odometry_poses.zip` (sequences 00 to 10). Convert with `kitti`.
- Sequences: `kitti_00` to `kitti_10`.

### Oxford Spires (7 sequences)

- Source: https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/
- Code: https://github.com/ori-drs/oxford_spires_dataset
- Hugging Face: https://huggingface.co/datasets/ori-drs/oxford_spires_dataset
- Extract one camera stream to PNG and interpolate the ground truth to the image timestamps. Convert with `tum`.
- Sequences: `spires_observatory_01`, `spires_observatory_02`, `spires_christchurch_02`, `spires_christchurch_03`, `spires_keble_02`, `spires_keble_03`, `spires_bodleian_02`.
