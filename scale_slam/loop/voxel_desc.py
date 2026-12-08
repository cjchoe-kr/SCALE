import numpy as np

_VOX_PROJ = {"R": None}  # fixed random projection (training-free, JL), lazy-init per C


def get_proj(C, proj_dim=128):
    R = _VOX_PROJ["R"]
    if R is None or R.shape != (C, proj_dim):
        R = np.random.RandomState(0).randn(C, proj_dim).astype(np.float32) / np.sqrt(proj_dim)
        _VOX_PROJ["R"] = R
    return R


def l2(G):
    return G / (np.linalg.norm(G, axis=-1, keepdims=True) + 1e-12)


def patch_3d(world_pts, conf, extrinsic, ph, pw):
    H, W = world_pts.shape[:2]
    Einv = np.linalg.inv(extrinsic.astype(np.float64))
    P = world_pts.reshape(-1, 3)
    Ph = np.concatenate([P, np.ones((len(P), 1))], 1)
    loc = (Einv @ Ph.T).T[:, :3].reshape(H, W, 3)
    locg = loc.reshape(ph, 14, pw, 14, 3).mean(axis=(1, 3)).reshape(-1, 3)  # [P,3]
    cg = conf.reshape(ph, 14, pw, 14).mean(axis=(1, 3)).reshape(-1)         # [P]
    med = np.median(np.linalg.norm(locg, axis=1)) + 1e-9
    locg = locg / med
    return locg.astype(np.float32), cg.astype(np.float32)


def desc_voxel_dino(loc, tok, w, n_bin=6, proj_dim=128, xy_ext=1.5, z_lo=0.0, z_hi=2.5):
    R = get_proj(tok.shape[1], proj_dim)           # shared JL projection
    tr = tok @ R                                   # [P, proj_dim]
    fx = (loc[:, 0] + xy_ext) / (2 * xy_ext) * n_bin - 0.5
    fy = (loc[:, 1] + xy_ext) / (2 * xy_ext) * n_bin - 0.5
    fz = (loc[:, 2] - z_lo) / (z_hi - z_lo) * n_bin - 0.5
    x0 = np.floor(fx).astype(int); y0 = np.floor(fy).astype(int); z0 = np.floor(fz).astype(int)
    dx = fx - x0; dy = fy - y0; dz = fz - z0
    nv = n_bin ** 3
    acc = np.zeros((nv, proj_dim), np.float32); ws = np.zeros(nv, np.float32)
    for cx in (0, 1):
        for cy in (0, 1):
            for cz in (0, 1):
                xi = np.clip(x0 + cx, 0, n_bin - 1)
                yi = np.clip(y0 + cy, 0, n_bin - 1)
                zi = np.clip(z0 + cz, 0, n_bin - 1)
                wgt = (dx if cx else 1 - dx) * (dy if cy else 1 - dy) * (dz if cz else 1 - dz) * w
                vid = xi * n_bin * n_bin + yi * n_bin + zi
                np.add.at(acc, vid, tr * wgt[:, None]); np.add.at(ws, vid, wgt)
    vf = acc / np.maximum(ws[:, None], 1e-9)       # [nv, proj_dim] soft-weighted mean
    return vf.reshape(-1).astype(np.float32), ws.astype(np.float32)


def voxel_centers(n_bin=6, xy_ext=1.5, z_lo=0.0, z_hi=2.5):
    cs = []
    for xi in range(n_bin):
        for yi in range(n_bin):
            for zi in range(n_bin):
                cx = (xi + 0.5) / n_bin * 2 * xy_ext - xy_ext
                cy = (yi + 0.5) / n_bin * 2 * xy_ext - xy_ext
                cz = (zi + 0.5) / n_bin * (z_hi - z_lo) + z_lo
                cs.append([cx, cy, cz])
    return np.array(cs, np.float32)  # [nv,3]
