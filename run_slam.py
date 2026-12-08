#!/usr/bin/env python
"""Image-only SLAM on one image sequence: forward + chunk align, loop
detection, loop-on re-inference, cascade back-end. Writes camera_poses.txt
(KITTI format) and reports ATE/RPE when a GT file is given. Backbone defaults
to Pi3; --backbone vggt / vggtomega swaps the frozen 3D foundation model.

Example:
  python run_slam.py --images data/office/images --out runs/office --dataset indoor
  python run_slam.py --images data/kitti_00/images --out runs/kitti_00 --dataset kitti \
                     --gt data/kitti_00/gt_pose_kitti.txt
  python run_slam.py --images data/office/images --out runs/office_vggt \
                     --dataset indoor --backbone vggt
"""
import argparse
import glob
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)

from scale_slam.pipeline import run                          # noqa: E402
from scale_slam.backend import run_cascade, assemble_poses, write_camera_poses  # noqa: E402

# (noloop, loop) config pair per (backbone, dataset). The loop descriptor
# always uses Pi3, so every config also carries the Pi3 weights path.
CONFIGS = {
    "pi3": {
        "indoor": ("configs/pi3_indoor_noloop.yaml", "configs/pi3_indoor.yaml"),
        "kitti":  ("configs/pi3_kitti_noloop.yaml", "configs/pi3_kitti.yaml"),
    },
    "vggt": {
        "indoor": ("configs/vggt_indoor_noloop.yaml", "configs/vggt_indoor.yaml"),
        "kitti":  ("configs/vggt_kitti_noloop.yaml", "configs/vggt_kitti.yaml"),
    },
    "vggtomega": {
        "indoor": ("configs/vggtomega_indoor_noloop.yaml", "configs/vggtomega_indoor.yaml"),
        "kitti":  ("configs/vggtomega_kitti_noloop.yaml", "configs/vggtomega_kitti.yaml"),
    },
}
DATASETS = ("indoor", "kitti")


def _find_chunk_dump(save_dir):
    """Locate the directory holding the chunk_*.npy dumps under a run directory."""
    files = glob.glob(os.path.join(save_dir, "**", "chunk_*.npy"), recursive=True)
    if not files:
        return None
    counts = {}
    for f in files:
        d = os.path.dirname(f)
        counts[d] = counts.get(d, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def detect_loops(chunk_dir, pairs_out, step, dataset, img_dir, weights=None, device="cuda"):
    """Run loop detection: Pi3 encoder voxel cache -> loop candidate pairs.txt.

    Near-range candidates (descriptor threshold) are unioned with far-range
    candidates (rank + essential-matrix verification), matching the paper's
    two-part detection policy.
    """
    import numpy as np
    import torch
    from scale_slam.loop.extract import extract
    from scale_slam.loop.detector import build_desc, detect_loops_salad_policy, filter_isolated_loops
    from scale_slam.loop.far_loops import detect_far_loops
    from scale_slam.common.chunks import load_pi3

    dev = torch.device(device)
    model = load_pi3(dev, weights)   # loop descriptor always uses the Pi3 encoder
    sg, occ, ctr, frames = extract(chunk_dir, model, dev, step)
    del model
    torch.cuda.empty_cache()
    cache = {"sg": sg.astype(np.float16), "occ": occ.astype(np.float16),
             "centers": ctr, "frames": frames.astype(np.int64)}
    Dc = build_desc(cache)

    near, _ = detect_loops_salad_policy(Dc)
    near = filter_isolated_loops(near)
    far, fdiag = detect_far_loops(Dc, dataset, img_dir)
    union = sorted(set(map(tuple, near)) | set(map(tuple, far)),
                   key=lambda p: (-p[0], -p[1]))                 # (j>i)

    os.makedirs(os.path.dirname(os.path.abspath(pairs_out)), exist_ok=True)
    with open(pairs_out, "w") as f:
        for j, i in union:
            f.write(f"{j} {i}\n")
    print(f"[loop] near {len(near)} + far {len(far)} "
          f"(candidates {fdiag['n_cand']} -> essential-pass {fdiag['n_pass']}) "
          f"-> union {len(union)} pairs -> {pairs_out}")
    return pairs_out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="directory of RGB frames")
    ap.add_argument("--out", required=True, help="output directory for the run")
    ap.add_argument("--dataset", default="indoor", choices=DATASETS,
                    help="config preset (input resolution)")
    ap.add_argument("--backbone", default="pi3", choices=list(CONFIGS),
                    help="frozen 3D foundation model backbone (default: pi3)")
    ap.add_argument("--weights", default=None,
                    help="Pi3 weights path (overrides config). With --backbone pi3 this "
                         "is the geometry backbone; it is always the loop descriptor. "
                         "VGGT / VGGT-Omega geometry weights are set in their configs.")
    ap.add_argument("--pairs", default=None,
                    help="use a precomputed loop pairs file instead of running loop detection")
    ap.add_argument("--gt", default=None, help="ground-truth poses (KITTI format) for ATE/RPE")
    ap.add_argument("--overlap", type=int, default=30, help="chunk overlap")
    ap.add_argument("--align", default="vox_aniso",
                    help="chunk align operator: vox_aniso (default, released variant) | "
                         "irls (plain robust IRLS as in the paper) | aniso | "
                         "svd (non-robust ablation baseline) | native (vendor)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    weights = os.path.abspath(args.weights) if args.weights else None
    images = os.path.abspath(args.images)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    cfg_noloop, cfg_loop = CONFIGS[args.backbone][args.dataset]
    step = 60 - args.overlap

    # 1. forward + chunk alignment (loop disabled) -> chunk dumps
    print("[1/4] forward + chunk alignment ...")
    fwd_dir = os.path.join(out, "forward")
    sd_fwd = run(images, cfg_noloop, align_method=args.align, loop_pairs=None,
                 exp_root=fwd_dir, chunk_overlap=args.overlap, pi3_weights=weights)
    chunk_dir = _find_chunk_dump(sd_fwd)
    assert chunk_dir, f"no chunk dumps produced under {sd_fwd}"

    # 2. loop detection
    if args.pairs:
        pairs = os.path.abspath(args.pairs)
        print(f"[2/4] using precomputed loop pairs {pairs}")
    else:
        print("[2/4] loop detection ...")
        pairs = detect_loops(chunk_dir, os.path.join(out, "loop_pairs.txt"), step,
                             args.dataset, images, weights, args.device)

    # 3. loop-on pass (reuse forward dumps) -> loop_pgo_dump.npz
    print("[3/4] loop-on pass (joint re-inference) ...")
    os.environ["LOOP_PGO_DUMP"] = "1"
    sd_loop = run(images, cfg_loop, align_method=args.align, loop_pairs=pairs,
                  exp_root=os.path.join(out, "loop"), chunk_overlap=args.overlap,
                  reuse_dump_dir=chunk_dir, pi3_weights=weights)
    npz = os.path.join(sd_loop, "loop_pgo_dump.npz")
    assert os.path.isfile(npz), f"loop dump missing: {npz}"

    # 4. cascade back-end -> final poses
    print("[4/4] cascade back-end (scale -> gate -> PGO -> divergence check) ...")
    import numpy as np
    z = np.load(npz, allow_pickle=True)
    D = {k: z[k] for k in z.files}
    final_chain, _native, info = run_cascade(D)
    poses = assemble_poses(final_chain, D)
    pose_file = os.path.join(out, "camera_poses.txt")
    write_camera_poses(poses, pose_file)
    print(f"      decision: {info['decision']}")
    print(f"      trajectory -> {pose_file}")

    if args.gt:
        from scale_slam.eval.ate import ate, rpe
        a = ate(pose_file, args.gt)
        r = rpe(pose_file, args.gt)
        print(f"      ATE = {a['ate_m']:.4f} m   "
              f"RPE_t = {r['rpe_trans_m']:.4f} m   RPE_r = {r['rpe_rot_deg']:.4f} deg")


if __name__ == "__main__":
    main()
