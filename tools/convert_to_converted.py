#!/usr/bin/env python3
"""Convert raw datasets into the layout expected by run_slam.py:
  {OUT}/{seq}/images/000000.png ...   RGB, 6-digit zero-padded, time-ordered
  {OUT}/{seq}/gt_pose_kitti.txt       KITTI 12-value (3x4) c2w, 1:1 with the images

Supported: tum (PNG frames named by timestamp + TUM-format GT), euroc (EuRoC ASL),
kitti (odometry, plain copy).
GT is synced per image timestamp (position lerp, quaternion slerp); images outside
the GT range are dropped so images and GT stay 1:1.
"""
import numpy as np, os, glob, shutil, argparse, csv


def quat_to_R(qx, qy, qz, qw):
    """XYZW scalar-last, normalized quaternion -> 3x3 rotation."""
    n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def slerp(q0, q1, a):
    """quaternion XYZW spherical lerp, factor a in [0,1]"""
    q0 = q0 / (np.linalg.norm(q0) + 1e-12)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1 = -q1
        d = -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / (np.linalg.norm(q) + 1e-12)
    th0 = np.arccos(np.clip(d, -1.0, 1.0))
    th = th0 * a
    q2 = q1 - q0 * d
    q2 = q2 / (np.linalg.norm(q2) + 1e-12)
    return q0 * np.cos(th) + q2 * np.sin(th)


def _interp_pose(img_ts, g_ts, gP, gQ):
    """Interpolate GT (g_ts, gP, gQ) at each img_ts(N,). Returns (keep_mask(N,), T(M,3,4))
       with M = number kept. gQ = XYZW, T = c2w 3x4."""
    order = np.argsort(g_ts)
    g_ts, gP, gQ = g_ts[order], gP[order], gQ[order]
    j = np.searchsorted(g_ts, img_ts) - 1
    keep = (j >= 0) & (j < len(g_ts) - 1)
    Ts = []
    for i in np.where(keep)[0]:
        jj = j[i]
        denom = g_ts[jj + 1] - g_ts[jj]
        a = 0.0 if denom < 1e-12 else (img_ts[i] - g_ts[jj]) / denom
        a = float(np.clip(a, 0.0, 1.0))
        p = (1 - a) * gP[jj] + a * gP[jj + 1]
        q = slerp(gQ[jj], gQ[jj + 1], a)
        R = quat_to_R(*q)
        T = np.eye(4)[:3, :4].copy()
        T[:3, :3] = R
        T[:3, 3] = p
        Ts.append(T)
    return keep, (np.stack(Ts) if Ts else np.zeros((0, 3, 4)))


def _write(out_seq, img_paths, T, link=False):
    """img_paths (kept order) -> images/000000.png, T(M,3,4) -> gt_pose_kitti.txt."""
    img_dir = os.path.join(out_seq, "images")
    os.makedirs(img_dir, exist_ok=True)
    assert len(img_paths) == len(T), f"img {len(img_paths)} != gt {len(T)}"
    for k, src in enumerate(img_paths):
        dst = os.path.join(img_dir, f"{k:06d}.png")
        if link:
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.abspath(src), dst)
        else:
            shutil.copyfile(src, dst)
    with open(os.path.join(out_seq, "gt_pose_kitti.txt"), "w") as f:
        for Ti in T:
            f.write(" ".join(f"{v:.9e}" for v in Ti.reshape(-1)) + "\n")
    print(f"  [{os.path.basename(out_seq)}] images={len(img_paths)} gt={len(T)} -> {out_seq}")


def load_tum(path):
    ts, P, Q = [], [], []
    for ln in open(path):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        v = [float(x) for x in ln.replace(",", " ").split()]
        if len(v) >= 8:
            ts.append(v[0]); P.append(v[1:4]); Q.append(v[4:8])  # XYZW
    return np.array(ts), np.array(P), np.array(Q)


def convert_tum(color_dir, gt_path, out_seq, link=False):
    """color/*.png (filename = timestamp) + TUM-format gt."""
    imgs = sorted(glob.glob(os.path.join(color_dir, "*.png")))
    img_ts = np.array([float(os.path.splitext(os.path.basename(p))[0]) for p in imgs])
    g_ts, gP, gQ = load_tum(gt_path)
    keep, T = _interp_pose(img_ts, g_ts, gP, gQ)
    kept = [imgs[i] for i in np.where(keep)[0]]
    _write(out_seq, kept, T, link=link)


def convert_euroc(seq_root, out_seq, link=False):
    """EuRoC: <seq>/mav0/cam0/data/<ns>.png + state_groundtruth_estimate0/data.csv (qw qx qy qz scalar-FIRST)"""
    cam = os.path.join(seq_root, "mav0", "cam0", "data")
    if not os.path.isdir(cam):
        cam = os.path.join(seq_root, "cam0", "data")
    gtcsv = os.path.join(seq_root, "mav0", "state_groundtruth_estimate0", "data.csv")
    if not os.path.exists(gtcsv):
        gtcsv = os.path.join(seq_root, "state_groundtruth_estimate0", "data.csv")
    imgs = sorted(glob.glob(os.path.join(cam, "*.png")))
    img_ts = np.array([float(os.path.splitext(os.path.basename(p))[0]) * 1e-9 for p in imgs])  # ns->s
    rows = list(csv.reader(open(gtcsv)))[1:]
    g_ts = np.array([float(r[0]) * 1e-9 for r in rows])
    gP = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in rows])
    # csv: qw qx qy qz (scalar-FIRST) -> XYZW
    gQ = np.array([[float(r[5]), float(r[6]), float(r[7]), float(r[4])] for r in rows])
    keep, T = _interp_pose(img_ts, g_ts, gP, gQ)
    kept = [imgs[i] for i in np.where(keep)[0]]
    _write(out_seq, kept, T, link=link)


def convert_kitti(image_dir, poses_path, out_seq, link=False):
    """KITTI: image_2/*.png (by index) + poses/XX.txt (already KITTI 12-value c2w). 1:1, no interpolation."""
    imgs = sorted(glob.glob(os.path.join(image_dir, "*.png")))
    M = np.loadtxt(poses_path)
    assert M.shape[1] == 12, f"kitti poses width {M.shape[1]}"
    T = M.reshape(-1, 3, 4)
    n = min(len(imgs), len(T))
    if len(imgs) != len(T):
        print(f"  WARN kitti img {len(imgs)} != poses {len(T)}, trunc {n}")
    _write(out_seq, imgs[:n], T[:n], link=link)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tum", "euroc", "kitti"])
    ap.add_argument("--out_seq", required=True)
    ap.add_argument("--color_dir"); ap.add_argument("--gt")
    ap.add_argument("--seq_root")
    ap.add_argument("--image_dir"); ap.add_argument("--poses")
    ap.add_argument("--link", action="store_true", help="symlink images instead of copy")
    a = ap.parse_args()
    if a.mode == "tum":
        convert_tum(a.color_dir, a.gt, a.out_seq, link=a.link)
    elif a.mode == "euroc":
        convert_euroc(a.seq_root, a.out_seq, link=a.link)
    elif a.mode == "kitti":
        convert_kitti(a.image_dir, a.poses, a.out_seq, link=a.link)
