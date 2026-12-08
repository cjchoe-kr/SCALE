import numpy as np
from scipy.sparse import csr_matrix
from .robust_sim3 import weighted_umeyama


def voxelize_pairs(p1, p2, w, ray, vs, robust=True, return_cov=False, medoid=False):
    N = len(p1)
    idx = np.floor(p1 / vs).astype(np.int64); mn = idx.min(0)
    d1 = int(idx[:, 1].max() - mn[1] + 1); d2 = int(idx[:, 2].max() - mn[2] + 1)
    key = (idx[:, 0] - mn[0]) * (d1 * d2) + (idx[:, 1] - mn[1]) * d2 + (idx[:, 2] - mn[2])
    _, inv = np.unique(key, return_inverse=True); inv = inv.ravel(); nv = inv.max() + 1
    aw = np.asarray(w, np.float64)
    if robust:
        oh0 = csr_matrix((aw, (np.arange(N), inv)), shape=(N, nv))
        ws0 = np.asarray(oh0.sum(0)).ravel()
        cen0 = (oh0.T @ p1) / ws0[:, None]
        dd = np.linalg.norm(p1 - cen0[inv], axis=1)
        s = np.median(dd) + 1e-9
        aw = aw / (1.0 + (dd / s) ** 2)          # Cauchy: down-weight far points
    oh = csr_matrix((aw, (np.arange(N), inv)), shape=(N, nv))
    ws = np.asarray(oh.sum(0)).ravel()
    cen1 = (oh.T @ p1) / ws[:, None]
    if medoid:
        # pick, per cell, the raw point nearest the centroid (stable-argsort, first per group = per-group argmin)
        dmed = np.linalg.norm(p1 - cen1[inv], axis=1)
        order = np.argsort(dmed, kind="stable")
        _, first = np.unique(inv[order], return_index=True)
        sel = order[first]                                   # [nv], unique(inv) ascending = 0..nv-1
        out = (p1[sel], p2[sel], ray[sel], ws)
    else:
        out = (cen1, (oh.T @ p2) / ws[:, None], (oh.T @ ray) / ws[:, None], ws)
    if not return_cov:
        return out
    # per-voxel covariance Sigma_v = sum aw*(p1-cen)(p1-cen)^T / ws  (6 symmetric components via csr)
    d = p1 - cen1[inv]                                   # [N,3] centered
    cov = np.zeros((nv, 3, 3), np.float64)
    for a in range(3):
        for b in range(a, 3):
            comp = np.asarray(csr_matrix((aw * d[:, a] * d[:, b], (np.arange(N), inv)),
                                         shape=(N, nv)).sum(0)).ravel() / ws
            cov[:, a, b] = comp
            if a != b:
                cov[:, b, a] = comp
    return out + (cov,)


def _skew_batch(v):
    """[N,3] -> [N,3,3] skew-symmetric."""
    N = len(v)
    K = np.zeros((N, 3, 3), np.float64)
    K[:, 0, 1] = -v[:, 2]; K[:, 0, 2] = v[:, 1]
    K[:, 1, 0] = v[:, 2];  K[:, 1, 2] = -v[:, 0]
    K[:, 2, 0] = -v[:, 1]; K[:, 2, 1] = v[:, 0]
    return K


def _so3_exp(phi):
    """so(3) -> SO(3) (Rodrigues)."""
    th = float(np.linalg.norm(phi))
    K = np.array([[0, -phi[2], phi[1]], [phi[2], 0, -phi[0]], [-phi[1], phi[0], 0]], np.float64)
    if th < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + (np.sin(th) / th) * K + ((1 - np.cos(th)) / (th * th)) * (K @ K)


def _estimate_w_ray(src, tgt, ray, wpt, lo=0.05, hi=1.0):
    """Estimate anisotropy from warm-start Umeyama residuals -> w_ray = sigma^2_lat/sigma^2_ray (clipped).

    Textured scenes give w_ray ~ 1 (isotropic, harmless); degenerate ones give a
    small w_ray. Parameter-free.
    """
    s, R, t = weighted_umeyama(src, tgt, wpt)
    r = (s * (R @ src.T)).T + t - tgt
    r_ray = (r * ray).sum(1)
    perp2 = ((r - r_ray[:, None] * ray) ** 2).sum(1)
    var_ray = float(np.average(r_ray ** 2, weights=wpt))
    var_lat = float(np.average(perp2, weights=wpt) / 2.0)
    return float(np.clip(var_lat / (var_ray + 1e-18), lo, hi)), (s, R, t)


def ray_anisotropic_sim3(src, tgt, ray, w_ray="auto", wpt=None, n_iter=15, init=None, lam=1e-9,
                         fix_scale=False, omega=None, aniso_dir=None, return_info=False):
    src = np.asarray(src, np.float64); tgt = np.asarray(tgt, np.float64)
    ddir = np.asarray(aniso_dir if aniso_dir is not None else ray, np.float64)
    ddir = ddir / (np.linalg.norm(ddir, axis=1, keepdims=True) + 1e-12)
    N = len(src)
    if wpt is None:
        wpt = np.ones(N)
    wpt = np.asarray(wpt, np.float64)

    warm = None
    if isinstance(w_ray, str) and w_ray == "auto":
        w_ray, warm = _estimate_w_ray(src, tgt, ddir, wpt)

    if init is not None:
        s, R, t = init
    elif warm is not None:
        s, R, t = warm                                     # reuse the Umeyama already solved during auto estimation
    else:
        s, R, t = weighted_umeyama(src, tgt, wpt)          # isotropic warm start
    s = float(s); R = np.asarray(R, np.float64).copy(); t = np.asarray(t, np.float64).reshape(3).copy()

    I3 = np.eye(3)
    if omega is not None:
        Omega = wpt[:, None, None] * np.asarray(omega, np.float64)        # [N,3,3] direct (NDT)
    else:
        dd = np.einsum('na,nb->nab', ddir, ddir)                          # [N,3,3]
        Omega = wpt[:, None, None] * (I3[None] - (1.0 - w_ray) * dd)      # [N,3,3]
    Sx_skew = _skew_batch(src)                             # [N,3,3]

    cols = slice(1, 7) if fix_scale else slice(0, 7)       # fix_scale -> drop scale col(0), 6-DOF (R,t)
    nc = 6 if fix_scale else 7
    H_last = np.eye(nc)
    for _ in range(n_iter):
        sRx = (s * (R @ src.T)).T                          # [N,3]
        r = sRx + t - tgt                                  # residual [N,3]
        # J_full = [sRx | -s·R·[x]_× | I]  (3×7), scale|rot|trans
        Mrot = -s * np.einsum('ab,nbc->nac', R, Sx_skew)   # [N,3,3] rotation block
        Jf = np.empty((N, 3, 7), np.float64)
        Jf[:, :, 0] = sRx
        Jf[:, :, 1:4] = Mrot
        Jf[:, :, 4:7] = np.broadcast_to(I3, (N, 3, 3))
        J = Jf[:, :, cols]                                 # [N,3,nc]
        JtO = np.einsum('nai,nab->nib', J, Omega)          # [N,nc,3]
        H = np.einsum('nib,nbj->ij', JtO, J)               # [nc,nc] = Fisher info (JᵀΩJ)
        g = np.einsum('nib,nb->i', JtO, r)                 # [nc]
        H_last = H
        try:
            delta = -np.linalg.solve(H + lam * np.eye(nc), g)
        except np.linalg.LinAlgError:
            break
        if fix_scale:
            R = R @ _so3_exp(delta[0:3]); t = t + delta[3:6]   # s fixed
        else:
            s = s * np.exp(delta[0]); R = R @ _so3_exp(delta[1:4]); t = t + delta[4:7]
        if np.linalg.norm(delta) < 1e-10:
            break
    if return_info:
        # at the final solution: Fisher H (=J^T Omega J) + weighted residual variance sigma^2. Sigma_pose = sigma^2 * H^-1.
        sRx = (s * (R @ src.T)).T
        r = sRx + t - tgt
        rOr = float(np.einsum('na,nab,nb->', r, Omega, r))
        dof = max(3 * len(src) - nc, 1)
        return float(s), R, t.reshape(3), H_last, float(rOr / dof)
    return float(s), R, t.reshape(3)
