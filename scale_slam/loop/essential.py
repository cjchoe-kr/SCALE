import os

import cv2
import numpy as np


def _sift_match_inlier(da, db, kpa, kpb, K, lowe, ransac_thr, ransac_prob):
    if da is None or db is None or len(kpa) < 8 or len(kpb) < 8:
        return 0.0, 0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m = bf.knnMatch(da, db, k=2)
    good = [p for p, q in (mm for mm in m if len(mm) == 2) if p.distance < lowe * q.distance]
    if len(good) < 8:
        return 0.0, len(good)
    pa = np.float32([kpa[g.queryIdx].pt for g in good])
    pb = np.float32([kpb[g.trainIdx].pt for g in good])
    E, mask = cv2.findEssentialMat(pa, pb, K, method=cv2.RANSAC, prob=ransac_prob, threshold=ransac_thr)
    if E is None or mask is None:
        return 0.0, len(good)
    return int(mask.sum()) / len(good), len(good)


def inlier_ratio(img_a, img_b, K, *, nfeatures=2000, lowe=0.75,
                 ransac_thr=1.0, ransac_prob=0.999):
    if img_a is None or img_b is None:
        return 0.0, 0
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    kpa, da = sift.detectAndCompute(img_a, None)
    kpb, db = sift.detectAndCompute(img_b, None)
    return _sift_match_inlier(da, db, kpa, kpb, K, lowe, ransac_thr, ransac_prob)


class EssentialVerifier:
    def __init__(self, K, *, img_dir=None, img_fmt="{:06d}.png", frame_paths=None,
                 nfeatures=2000, lowe=0.75, ransac_thr=1.0, ransac_prob=0.999):
        self.K = np.asarray(K, np.float64)
        self.img_dir = img_dir
        self.img_fmt = img_fmt
        self.frame_paths = frame_paths   # explicit frame-ordered path list (overrides img_dir/img_fmt)
        self.lowe = lowe
        self.ransac_thr = ransac_thr
        self.ransac_prob = ransac_prob
        self._sift = cv2.SIFT_create(nfeatures=nfeatures)
        self._fc = {}     # frame_idx -> (keypoints, descriptors)

    def _frame_path(self, fidx):
        if self.frame_paths is not None:
            return self.frame_paths[fidx]
        if self.img_dir is None:
            raise ValueError("EssentialVerifier.feat: neither frame_paths nor img_dir is set")
        return os.path.join(self.img_dir, self.img_fmt.format(fidx))

    def feat(self, fidx):
        """frame index -> (keypoints, descriptors), cached. Loads grayscale from the
        frame_paths list when given, else from img_dir/img_fmt."""
        if fidx not in self._fc:
            im = cv2.imread(self._frame_path(fidx), cv2.IMREAD_GRAYSCALE)
            self._fc[fidx] = self._sift.detectAndCompute(im, None) if im is not None else (None, None)
        return self._fc[fidx]

    def inlier_ratio(self, fa, fb):
        """A pair of frame indices -> essential inlier ratio (cached). return (ratio, n_good)."""
        kpa, da = self.feat(fa)
        kpb, db = self.feat(fb)
        return _sift_match_inlier(da, db, kpa, kpb, self.K, self.lowe, self.ransac_thr, self.ransac_prob)


def verify_chunk_loops(pairs, center_frame_fn, verifier, thr=0.5):
    kept, info = [], []
    for (a, b) in pairs:
        r, ng = verifier.inlier_ratio(center_frame_fn(a), center_frame_fn(b))
        info.append((a, b, float(r), int(ng)))
        if r >= thr:
            kept.append((a, b))
    return kept, info
