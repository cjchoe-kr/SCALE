import os
import numpy as np


def get_align_fn(method=None, ndt_vsize=None):
    method = (method if method is not None else os.environ.get("SCALE_SLAM_ALIGN", "")).lower()

    if method == "irls":
        from .robust_sim3 import irls_huber_sim3

        def _irls_fn(all_pts1, all_pts2, all_weights, rays=None):
            # robust IRLS Sim(3) on the raw points (rays ignored)
            _s, _R, _t = irls_huber_sim3(all_pts2, all_pts1, max_iter=10, delta_factor=1.345)[:3]
            return (float(_s),
                    np.asarray(_R, dtype=np.float64),
                    np.asarray(_t, dtype=np.float64).reshape(3))
        return _irls_fn

    if method == "svd":
        # ablation arm: non-robust closed-form Umeyama (SwiftVGGT-style SVD baseline).
        # with a huge delta_factor, irls_huber_sim3 is a no-op (= standard Umeyama).
        from .robust_sim3 import irls_huber_sim3

        def _svd_fn(all_pts1, all_pts2, all_weights, rays=None):
            _s, _R, _t = irls_huber_sim3(all_pts2, all_pts1, max_iter=1, delta_factor=1e12)[:3]
            return (float(_s),
                    np.asarray(_R, dtype=np.float64),
                    np.asarray(_t, dtype=np.float64).reshape(3))
        return _svd_fn

    if method in ("aniso", "vox_aniso"):
        # ray-anisotropic align: robust scale + ray-anisotropic R/t (depth direction
        # down-weighted). Falls back to robust-only when rays are not provided.
        from .robust_sim3 import irls_huber_sim3
        from .aniso import ray_anisotropic_sim3, voxelize_pairs
        from .voxel_size import _adaptive_vsize
        _wr = float(os.environ.get("ANISO_WRAY", "0.5"))
        _vox = (method == "vox_aniso")

        def _aniso_fn(all_pts1, all_pts2, all_weights, rays=None):
            if rays is None:                                   # fallback = robust only
                rob = irls_huber_sim3(all_pts2, all_pts1, max_iter=10, delta_factor=1.345)[:3]
                return (float(rob[0]), np.asarray(rob[1], np.float64), np.asarray(rob[2], np.float64).reshape(3))
            ry = np.asarray(rays, np.float64)
            adir = om = None
            if _vox:                                           # voxel: aggregate first (a few hundred entities)
                _fine = float(os.environ.get("ANISO_VOX_FINE", "0.5"))   # <1 = finer cells, preserves structure
                _mode = os.environ.get("ANISO_VOX_MODE", "ray")          # ray | pca | ndt
                _medoid = os.environ.get("ANISO_VOX_MEDOID", "0") == "1"  # ablation: cell rep = raw point
                vs = _adaptive_vsize(np.asarray(all_pts1, np.float64)) * _fine
                if _mode == "ray":
                    p1, p2, ry, w = voxelize_pairs(np.asarray(all_pts1, np.float64), np.asarray(all_pts2, np.float64),
                                                   np.asarray(all_weights, np.float64), ry, vs, robust=True,
                                                   medoid=_medoid)
                else:
                    p1, p2, ry, w, cov = voxelize_pairs(np.asarray(all_pts1, np.float64), np.asarray(all_pts2, np.float64),
                                                        np.asarray(all_weights, np.float64), ry, vs, robust=True, return_cov=True)
                    ev, evec = np.linalg.eigh(cov)             # ascending eigenvalues [nv,3],[nv,3,3]
                    if _mode == "pca":                          # down-weight the max-variance (depth elongation) axis
                        adir = evec[:, :, -1]
                    elif _mode == "ndt":                        # Omega = inv(Sigma+reg), trace-normalized
                        reg = (ev[:, -1].mean() * 1e-2) + 1e-9
                        evr = ev + reg                          # eigenvalue floor
                        prec = np.einsum('nij,nj,nkj->nik', evec, 1.0 / evr, evec)   # inv(Sigma+reg)
                        tr = np.einsum('nii->n', prec)
                        om = prec * (3.0 / (tr[:, None, None] + 1e-12))              # trace -> 3 (native scale)
            else:
                p1, p2, w = all_pts1, all_pts2, all_weights
            rob = irls_huber_sim3(p2, p1, max_iter=10, delta_factor=1.345)[:3]   # voxel (or raw) R,t,scale
            # scale is estimated on the raw 8000 points: voxel-centroid compression
            # biases the scale and adds variance (drift). R/t stay from the voxel fit.
            if _vox and os.environ.get("ANISO_VOX_RAWSCALE", "1") != "0":   # scale=raw, R/t=voxel
                _sraw = irls_huber_sim3(np.asarray(all_pts2, np.float64), np.asarray(all_pts1, np.float64),
                                        max_iter=10, delta_factor=1.345)[0]
                rob = (float(_sraw), rob[1], rob[2])
            s, R, t = ray_anisotropic_sim3(p2, p1, ry, w_ray=_wr, wpt=w, init=rob, fix_scale=True,
                                           aniso_dir=adir, omega=om)
            return (float(s), np.asarray(R, np.float64), np.asarray(t, np.float64).reshape(3))
        return _aniso_fn

    return None  # native = vendor robust IRLS (no injection)
