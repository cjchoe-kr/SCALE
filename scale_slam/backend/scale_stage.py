"""Scale stage: global log-scale least squares over the chunk graph. The scale
gauge is fixed before touching rotation/translation; loop scale edges enter
unverified: the estimator is linear and closed-form, so a single wrong edge
is only averaged down.

Edge convention (a, b, lr): lr = g_a - g_b, g_k = log(local scale of chunk k).
  chain  s[k] = align(chunk_{k+1} -> chunk_k) = sigma_k / sigma_{k+1}   -> lr = +log s[k]
  loop   s_ab = sigma_b / sigma_a                                       -> lr = -log s_ab
"""
import numpy as np


def norm_edge(a, b, lr):
    """Normalize an edge to a < b; flipping the direction negates the log-ratio."""
    return (a, b, lr) if a < b else (b, a, -lr)


def solve_scale_lsq(edges, nchunk):
    """Weighted least squares on log-scale. edges = [(a, b, lr, w)].

    Minimizes sum_e w_e (g_a - g_b - lr)^2. Returns g[nchunk] with the gauge
    fixed at g[0] = 0 (downstream only uses differences, so the gauge is free).
    Assumes the graph is connected (the chain edges guarantee this).
    """
    m = len(edges)
    if m == 0 or nchunk <= 1:
        return np.zeros(nchunk)
    A = np.zeros((m, nchunk))
    b = np.zeros(m)
    w = np.zeros(m)
    for i, (a, bb, lr, wi) in enumerate(edges):
        a = int(a); bb = int(bb)
        A[i, a] += 1.0
        A[i, bb] -= 1.0
        b[i] = lr
        w[i] = wi
    sw = np.sqrt(np.maximum(w, 0.0))
    Aw = A * sw[:, None]
    bw = b * sw
    g = np.zeros(nchunk)
    g[1:] = np.linalg.lstsq(Aw[:, 1:], bw, rcond=None)[0]
    return g


def solve_scale_lsq_huber(edges, nchunk, iters=5):
    """Huber IRLS variant that down-weights inconsistent loop scale edges.

    Residual r_e = g_a - g_b - lr; delta = 1.345 * 1.4826 * MAD over loop residuals.
    Chain (adjacent) edges keep full weight -- they are the trusted backbone.
    iters=0 reduces to the plain-L2 closed form of solve_scale_lsq.
    """
    ew = [w for (_, _, _, w) in edges]
    g = solve_scale_lsq(edges, nchunk)
    for _ in range(iters):
        r = np.array([g[a] - g[b] - lr for (a, b, lr, _) in edges])
        is_loop = np.array([b != a + 1 for (a, b, _, _) in edges])
        if is_loop.sum() == 0:
            break
        mad = np.median(np.abs(r[is_loop] - np.median(r[is_loop]))) + 1e-9
        delta = 1.345 * 1.4826 * mad
        hub = np.minimum(1.0, delta / (np.abs(r) + 1e-12))
        w_new = [(ew[i] * (hub[i] if is_loop[i] else 1.0)) for i in range(len(edges))]
        g = solve_scale_lsq([(a, b, lr, w_new[i]) for i, (a, b, lr, _) in enumerate(edges)], nchunk)
    return g


def scale_corrected_chain(D):
    chain_s = D["chain_s"]
    n = len(chain_s) + 1
    adj = [norm_edge(k, k + 1, float(np.log(chain_s[k]))) for k in range(n - 1)]
    loops = [norm_edge(int(a), int(b), -float(np.log(s)))
             for (a, b), s in zip(D["loop_ij"], D["loop_s"]) if s > 0 and a != b]
    ee = [(a, b, lr, 1.0) for a, b, lr in adj + loops]
    g = solve_scale_lsq_huber(ee, n, iters=0)
    return [(float(np.exp(g[k] - g[k + 1])), D["chain_R"][k], D["chain_t"][k])
            for k in range(n - 1)]
