import numpy as np
from scipy.spatial import cKDTree


def _adaptive_vsize(pts, target_ppc=16, seed=0, sub_n=600):
    n = len(pts)
    span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    if n < 10:
        return span / 20.0
    sub = pts[np.random.default_rng(seed).choice(n, min(sub_n, n), replace=False)]
    try:
        dd, _ = cKDTree(sub).query(sub, k=2)   # 600 samples give enough nn statistics
        nn = dd[:, 1]; nn = nn[np.isfinite(nn) & (nn > 0)]
        return float(np.sqrt(target_ppc) * np.median(nn)) if len(nn) else span / 20.0
    except Exception:
        return span / 20.0
