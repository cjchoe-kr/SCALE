import argparse
import numpy as np
from pathlib import Path

from .readout import l2, mean_descriptor


def build_desc(cache, centering="transductive", warmup=200):
    sg = cache["sg"].astype(np.float32); occ = cache["occ"].astype(np.float32); ctr = cache["centers"]
    n = sg.shape[0]
    D = np.stack([mean_descriptor(sg[k], occ[k], ctr, use_geom=False, use_appear=True,
                                khop=1, temp=0.3) for k in range(n)])
    D = l2(D)
    if centering == "transductive":
        Dc = l2(D - D.mean(0, keepdims=True))
    elif centering == "warmup":
        N = min(warmup, n); Dc = l2(D - D[:N].mean(0, keepdims=True))   # causal
    else:
        Dc = D
    return Dc


def _apply_nms_filter(loop_closures, nms_threshold):
    """NMS filter matching SALAD's LoopModel. loop_closures = [(idx1<idx2, sim)]."""
    if not loop_closures or nms_threshold <= 0:
        return loop_closures
    sorted_loops = sorted(loop_closures, key=lambda x: x[2], reverse=True)
    filtered, suppressed = [], set()
    max_frame = max(max(a, b) for a, b, _ in loop_closures)
    for idx1, idx2, sim in sorted_loops:
        if idx1 in suppressed or idx2 in suppressed:
            continue
        filtered.append((idx1, idx2, sim))
        rng = set()
        rng.update(range(max(0, idx1 - nms_threshold), min(idx1 + nms_threshold + 1, idx2)))
        rng.update(range(max(idx1 + 1, idx2 - nms_threshold), min(idx2 + nms_threshold + 1, max_frame + 1)))
        suppressed.update(rng)
    return filtered


def detect_loops_salad_policy(Dc, sim_thr=0.85, top_k=5, nms_thr=25, excl_window=60):
    """SALAD find_loop_closures logic plus a temporal-window exclusion.

    Each frame is masked over +/-excl_window (and self) *before* the top-k ranking,
    so only genuine revisits enter the top-k. excl_window=0 excludes only self.
    """
    n = len(Dc)
    sim = Dc @ Dc.T                       # cosine (Dc l2-normed)
    W = excl_window                       # exclusion window
    loop_closures = []
    for i in range(n):
        row = sim[i].copy()
        lo, hi = max(0, i - W), min(n, i + W + 1)
        row[lo:hi] = -np.inf              # exclude +/-W (and self) before ranking
        order = np.argsort(-row)
        cnt = 0
        for nb in order:
            cnt += 1
            if cnt > top_k:
                break
            s = float(sim[i, nb])
            if s > sim_thr and abs(i - nb) > W:   # already gap>W from the mask
                a, b = (i, nb) if i < nb else (nb, i)
                loop_closures.append((a, b, s))
    loop_closures = list(set(loop_closures))
    loop_closures.sort(key=lambda x: x[2], reverse=True)
    loop_closures = _apply_nms_filter(loop_closures, nms_thr)
    pairs = [(max(a, b), min(a, b)) for a, b, _ in loop_closures]   # (j>i)
    return pairs, len(loop_closures)


def filter_isolated_loops(pairs, support_T=150, support_min=1):
    """Reject perceptual-aliasing false loops via a loop-consistency support filter.

    The support of a loop (q,m) is the number of other loops whose endpoints both lie
    within +/-support_T; loops with support < support_min are dropped. Uses only the
    detected loop frame indices (no GT). support_min <= 0 disables the filter.
    """
    if support_min <= 0:
        return pairs
    kept = []
    for (q, m) in pairs:
        sup = sum(1 for (q2, m2) in pairs if (q2, m2) != (q, m)
                  and abs(q2 - q) <= support_T and abs(m2 - m) <= support_T)
        if sup >= support_min:
            kept.append((q, m))
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="voxel_cache npz (sg/occ/centers/frames)")
    ap.add_argument("--out", required=True, help="output pairs.txt")
    ap.add_argument("--centering", default="transductive", choices=["transductive", "warmup", "raw"])
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--sim_thr", type=float, default=0.85)   # SALAD default
    ap.add_argument("--top_k", type=int, default=5)          # SALAD default
    ap.add_argument("--nms", type=int, default=25)           # SALAD default
    ap.add_argument("--excl_window", type=int, default=60)   # temporal exclusion window
    ap.add_argument("--support_T", type=int, default=150)    # support neighbor radius
    ap.add_argument("--support_min", type=int, default=1)    # min neighbors (0=off); aliasing reject
    args = ap.parse_args()

    cache = np.load(args.cache)
    fidx = cache["frames"]
    assert np.array_equal(fidx, np.arange(len(fidx))), \
        f"frame index is not a contiguous 0..n-1 (img_list order broken): {fidx[:5]}..{fidx[-3:]}"
    Dc = build_desc(cache, args.centering, args.warmup)
    pairs, npre = detect_loops_salad_policy(Dc, args.sim_thr, args.top_k, args.nms, args.excl_window)
    n_raw = len(pairs)
    pairs = filter_isolated_loops(pairs, args.support_T, args.support_min)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for j, i in pairs:
            f.write(f"{j} {i}\n")
    print(f"[loop] {len(pairs)} pairs (raw {n_raw} pre-NMS {npre}, support filter drop {n_raw-len(pairs)}) "
          f"[{args.centering}, excl_window={args.excl_window} nms={args.nms} support>={args.support_min}@T{args.support_T}] -> {args.out}")


if __name__ == "__main__":
    main()
