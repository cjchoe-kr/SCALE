import numpy as np


def l2(G):
    return G / (np.linalg.norm(G, axis=-1, keepdims=True) + 1e-12)


def mean_descriptor(sg, occ, centers, use_geom=False, use_appear=True,
                  sigma=0.5, khop=1, temp=0.3, occ_thr=1e-3):
    """Single-frame readout: occupancy-weighted mean readout [d]."""
    nv, d = sg.shape
    mask = occ > occ_thr
    m = int(mask.sum())
    if m < 2:
        w = occ[:, None]
        return ((sg * w).sum(0) / (w.sum() + 1e-9)).astype(np.float32)
    H = sg[mask].astype(np.float32)          # [m,d] node appearance
    C = centers[mask].astype(np.float32)     # [m,3] camera-frame center
    wv = occ[mask].astype(np.float32)        # [m] occupancy weight
    logits = np.zeros((m, m), np.float32)
    if use_appear:
        Hn = l2(H)
        logits += Hn @ Hn.T                  # appearance cos-sim
    if use_geom:
        D = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=2)  # relative dist (rot-inv)
        logits += -D / sigma                 # distance kernel
    logits /= max(temp, 1e-6)
    logits -= logits.max(1, keepdims=True)
    A = np.exp(logits); A /= A.sum(1, keepdims=True)
    Hm = H.copy()
    for _ in range(khop):
        Hm = l2(Hm + A @ Hm)                 # residual message passing
    desc = (Hm * wv[:, None]).sum(0) / (wv.sum() + 1e-9)   # occ-weighted MEAN readout
    return desc.astype(np.float32)
