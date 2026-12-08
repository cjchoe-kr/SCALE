import sys
import json
from pathlib import Path
import numpy as np


def load_kitti(p):
    M = np.loadtxt(p)
    if M.ndim == 1:
        M = M[None, :]
    nrm = M.shape[1]
    T = np.tile(np.eye(4), (len(M), 1, 1))
    if nrm == 12:
        T[:, :3, :4] = M.reshape(-1, 3, 4)
    elif nrm == 16:
        T = M.reshape(-1, 4, 4)
    else:
        raise ValueError(f'pose width {nrm}')
    return T


def trans_umeyama_ate(P_est, P_gt):
    """translation-part Umeyama alignment RMSE (= evo_ape --pose_relation trans_part -as)."""
    n = min(len(P_est), len(P_gt))
    X = P_est[:n, :3, 3].astype(np.float64)
    Y = P_gt[:n, :3, 3].astype(np.float64)
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / n)
    d = np.ones(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[-1] = -1
    R = U @ np.diag(d) @ Vt
    s = (D * d).sum() / ((Xc ** 2).sum() / n)
    Xa = (s * (R @ X.T)).T + (my - s * R @ mx)
    rmse = float(np.sqrt(((Xa - Y) ** 2).sum(axis=1).mean()))
    return rmse, float(s)


def rpe(exp_dir_or_poses, gt_path, delta=1):
    """Relative pose error (RPE): local drift as trans(m)+rot(deg) RMSE.
    The estimate is first corrected by the global Umeyama scale (= evo_rpe -as).
    delta = frame gap. RPE_i = (G_i^-1 G_{i+d})^-1 (P_i^-1 P_{i+d})."""
    p = Path(exp_dir_or_poses)
    pose_f = p / "camera_poses.txt" if p.is_dir() else p
    P = load_kitti(str(pose_f)).astype(np.float64)
    G = load_kitti(gt_path).astype(np.float64)
    n = min(len(P), len(G)); P = P[:n].copy(); G = G[:n]
    # global scale correction (translation Umeyama scale)
    _, s = trans_umeyama_ate(P, G)
    P[:, :3, 3] *= s
    te, re = [], []
    for i in range(0, n - delta):
        dP = np.linalg.inv(P[i]) @ P[i + delta]
        dG = np.linalg.inv(G[i]) @ G[i + delta]
        E = np.linalg.inv(dG) @ dP
        te.append(float(np.linalg.norm(E[:3, 3])))
        re.append(float(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1)))))
    te = np.array(te); re = np.array(re)
    return {"rpe_trans_m": float(np.sqrt((te ** 2).mean())),
            "rpe_rot_deg": float(np.sqrt((re ** 2).mean())),
            "n_pair": int(len(te)), "delta": delta, "scale": float(s)}


def ate(exp_dir_or_poses, gt_path):
    p = Path(exp_dir_or_poses)
    pose_f = p / "camera_poses.txt" if p.is_dir() else p
    P_est = load_kitti(str(pose_f))
    P_gt = load_kitti(gt_path)
    n = min(len(P_est), len(P_gt))
    rmse, s = trans_umeyama_ate(P_est[:n], P_gt[:n])
    return {"poses": str(pose_f), "n_pose": int(n), "ate_m": rmse, "umeyama_scale": s}


def main():
    out = ate(sys.argv[1], sys.argv[2])
    st = Path(sys.argv[1]) / "stage_timing.json"
    if st.exists():
        out["stage_timing"] = json.loads(st.read_text())
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
