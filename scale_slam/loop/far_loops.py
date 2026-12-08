import glob
import os

import numpy as np

from .essential import EssentialVerifier

# Camera matrices per dataset preset, used only for the essential-matrix check.
# A sibling intrinsic.txt next to the image directory overrides these.
_INTRINSICS = {
    "indoor": np.array([[611.44, 0, 433.88], [0, 611.44, 239.95], [0, 0, 1]], np.float64),
    "kitti":  np.array([[718.856, 0, 607.1928], [0, 718.856, 185.2157], [0, 0, 1]], np.float64),
}


def image_paths(img_dir):
    """Frame-ordered image paths, matching the pipeline's sorted glob (jpg + png)."""
    return sorted(glob.glob(os.path.join(img_dir, "*.jpg")) +
                  glob.glob(os.path.join(img_dir, "*.png")))


def load_intrinsic(dataset, img_dir=None):
    if img_dir is not None:
        cand = os.path.join(os.path.dirname(os.path.abspath(img_dir)), "intrinsic.txt")
        if os.path.isfile(cand):
            row = np.loadtxt(cand)
            row = row[0] if row.ndim == 2 else row
            fx, fy, cx, cy = (float(v) for v in row[:4])
            return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
    if dataset not in _INTRINSICS:
        raise ValueError(f"no intrinsic preset for dataset '{dataset}' and no intrinsic.txt "
                         f"beside {img_dir}")
    return _INTRINSICS[dataset]


def detect_far_loops(Dc, dataset, img_dir, *, gap_min=300, topk=3, q=5,
                     ess_thr=0.6, step=30):
    n = len(Dc)
    diag = {"n_cand": 0, "n_pass": 0}
    if n <= topk + 1:
        return [], diag

    # phase 1: gap-gated top-k candidates (rank only, no similarity threshold),
    # deduplicated to the best-scoring pair per chunk-pair cell to bound the budget.
    S = Dc @ Dc.T
    cand = {}                                    # (chunk_a, chunk_b) -> (sim, j, i)
    for j in range(0, n, q):
        row = S[j].copy()
        lo, hi = max(0, j - gap_min), min(n, j + gap_min + 1)
        row[lo:hi] = -np.inf                     # temporal gap gate (far-range only)
        for i in np.argpartition(row, -topk)[-topk:]:
            if not np.isfinite(row[i]):
                continue
            a, b = (int(i), j) if i < j else (j, int(i))
            key = (a // step, b // step)
            if key not in cand or row[i] > cand[key][0]:
                cand[key] = (float(row[i]), b, a)
    cands = sorted(cand.values(), key=lambda x: -x[0])
    diag["n_cand"] = len(cands)
    if not cands:
        return [], diag

    # phase 2: SIFT + RANSAC essential inlier ratio; keep candidates above ess_thr.
    K = load_intrinsic(dataset, img_dir)
    ver = EssentialVerifier(K, frame_paths=image_paths(img_dir))
    kept = []
    for sim, j, i in cands:
        r, _ = ver.inlier_ratio(j, i)
        if r >= ess_thr:
            kept.append((j, i))
    diag["n_pass"] = len(kept)
    return kept, diag
