import os
import sys
import tempfile

import numpy as np

_VENDOR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "vendor"))
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

from loop_utils.sim3utils import accumulate_sim3_transforms          # noqa: E402
from scale_slam.eval.ate import ate, rpe                             # noqa: E402


def assemble_poses(opt_chain, D):
    """Optimized relative chain + dumped extrinsics -> list of [4,4] world poses."""
    abs_chain = accumulate_sim3_transforms(opt_chain)   # absolute of chunk 1..N-1
    n_img = int(D["n_img"])
    ranges = D["cam_ranges"]
    extr = D["cam_extr"]
    nchunk = len(extr)
    assert nchunk == len(D["chunk_indices"]) == len(opt_chain) + 1, \
        f"chunk count mismatch: extr={nchunk} cidx={len(D['chunk_indices'])} chain+1={len(opt_chain)+1}"
    poses = [None] * n_img
    r0 = ranges[0]
    for i, idx in enumerate(range(int(r0[0]), int(r0[1]))):
        if idx < n_img:
            poses[idx] = np.asarray(extr[0][i], np.float64)
    for k in range(1, nchunk):
        s, R, t = abs_chain[k - 1]
        S = np.eye(4)
        S[:3, :3] = s * R
        S[:3, 3] = t
        rk = ranges[k]
        ek = extr[k]
        for i, idx in enumerate(range(int(rk[0]), int(rk[1]))):
            if idx < n_img:
                T = S @ np.asarray(ek[i], np.float64)
                T[:3, :3] /= s
                poses[idx] = T          # last-write-wins
    return [p if p is not None else np.eye(4) for p in poses]


def write_camera_poses(poses, path):
    """Write poses as KITTI-style flattened 4x4 rows (one pose per line)."""
    with open(path, "w") as f:
        for p in poses:
            f.write(" ".join(str(x) for x in np.asarray(p).flatten()) + "\n")


def assemble_and_eval(opt_chain, D, gt_path, tag=""):
    """Assemble poses and evaluate ATE / RPE against a KITTI-format ground truth.

    Returns (ate_m, rpe_trans_m, rpe_rot_deg).
    """
    poses = assemble_poses(opt_chain, D)
    tmpd = tempfile.mkdtemp(prefix=f"pgo_{tag}_")
    pose_f = os.path.join(tmpd, "camera_poses.txt")
    write_camera_poses(poses, pose_f)
    a = ate(tmpd, gt_path)["ate_m"]
    r = rpe(tmpd, gt_path)
    import shutil
    shutil.rmtree(tmpd, ignore_errors=True)
    return a, r["rpe_trans_m"], r["rpe_rot_deg"]
