"""Always-on cascade back-end: scale stage, consistency gate, gated Sim(3) PGO,
divergence check. Maps a loop dump to the final corrected relative chain. The two
constants (GATE_K, TAU) are fixed on a development split and never touched on
held-out sequences.
"""
import numpy as np

from .scale_stage import norm_edge, scale_corrected_chain
from .pose_stage import post_scale_gate, run_pgo, accumulate_sim3_transforms

GATE_K = 3.0     # translation-misclosure gate multiple of the median
TAU = 0.15       # divergence tolerance (fraction of trajectory extent)


def _native_chain(D):
    n = len(D["chain_s"]) + 1
    return [(float(D["chain_s"][i]), D["chain_R"][i], D["chain_t"][i]) for i in range(n - 1)]


def centers(chain, nchunk):
    """Absolute chunk centers from a relative chain (chunk 0 at the origin)."""
    acc = [(1.0, np.eye(3), np.zeros(3))] + list(accumulate_sim3_transforms(chain))
    return np.array([acc[k][2] for k in range(nchunk)])


def far_misclosure_max(D):
    """Largest |log-scale misclosure| among loop edges vs. the chained scale.

    A diagnostic on how much scale drift the loop edges disagree with; the
    cascade keeps the scale stage always on, so this is reported, not gated.
    """
    chain_s = D["chain_s"]
    vals = []
    for (a, b), s in zip(D["loop_ij"], D["loop_s"]):
        a, b = int(a), int(b)
        if s <= 0 or a == b:
            continue
        lo, hi = min(a, b), max(a, b)
        chained = float(sum(np.log(chain_s[k]) for k in range(lo, hi)))
        vals.append(abs(norm_edge(a, b, -float(np.log(s)))[2] - chained))
    return max(vals) if vals else 0.0


def run_cascade(D, gate_k=GATE_K, tau=TAU):
    """Run the full back-end on a loop dump.

    Returns (final_chain, native_chain, info) where info records the decision path.
    """
    n = len(D["chain_s"]) + 1
    N = len(D["loop_ij"])
    native = _native_chain(D)
    info = {"n_chunk": n, "n_loop": int(N), "gate_k": gate_k, "tau": tau}

    mis = far_misclosure_max(D)
    info["far_misclosure_max"] = float(mis)

    # stage 1: scale gauge (always on when loops exist)
    use_scale = N > 0
    chain = scale_corrected_chain(D) if use_scale else native
    info["scale_stage"] = bool(use_scale)

    if N == 0:
        info["decision"] = "no loops, chain unchanged"
        return chain, native, info

    # stage 2 + 3: gate then gated PGO on the scale-corrected chain
    mask, tmis, thr = post_scale_gate(D, chain, gate_k)
    Din = {**D,
           "chain_s": np.array([r[0] for r in chain]),
           "chain_R": np.stack([np.asarray(r[1]) for r in chain]),
           "chain_t": np.stack([np.asarray(r[2]).reshape(3) for r in chain])}
    pgo = run_pgo(Din, mask)

    # stage 4: divergence self-check
    c0, c1 = centers(chain, n), centers(pgo, n)
    extent = np.linalg.norm(c0.max(0) - c0.min(0)) + 1e-9
    div = float(np.median(np.linalg.norm(c1 - c0, axis=1)) / extent)
    info.update({"gated_loops": int(mask.sum()), "divergence": div})
    if div <= tau:
        info["decision"] = f"PGO accepted (gated {int(mask.sum())}/{N}, div {div:.3f})"
        return pgo, native, info
    info["decision"] = f"PGO rejected (div {div:.3f} > {tau}), fall back to scale-corrected chain"
    return chain, native, info
