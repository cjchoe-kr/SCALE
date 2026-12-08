import os

import numpy as np


# -------------------------------------------------------------------- core math
def weighted_umeyama(X, Y, w, sym_scale=None):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    N = X.shape[0]
    assert X.shape == Y.shape and X.shape[1] == 3
    assert w.shape == (N,)

    W = w.sum()
    if W < 1e-12:
        # degenerate: all weights ~ 0 -> fall back to identity
        return 1.0, np.eye(3), np.zeros(3)

    mu_x = (w[:, None] * X).sum(axis=0) / W
    mu_y = (w[:, None] * Y).sum(axis=0) / W
    Xc = X - mu_x
    Yc = Y - mu_y

    # Weighted cross-cov: Sxy = X^T diag(w) Y / W  (with centering)
    # Note: this is shape (3, 3).
    Sxy = (Xc * w[:, None]).T @ Yc / W
    U, D, Vt = np.linalg.svd(Sxy)
    V = Vt.T
    sgn = float(np.sign(np.linalg.det(V @ U.T)))
    if sgn == 0.0:
        sgn = 1.0
    C = np.eye(3)
    C[-1, -1] = sgn
    R = V @ C @ U.T

    var_x = (w * (Xc ** 2).sum(axis=1)).sum() / W
    if sym_scale is None:
        sym_scale = os.environ.get("UMEYAMA_SYM_SCALE", "0") != "0"
    if sym_scale:
        var_y = (w * (Yc ** 2).sum(axis=1)).sum() / W
        s = float(np.sqrt((var_y + 1e-12) / (var_x + 1e-12)))
    else:
        c_vec = np.ones(3)
        c_vec[-1] = sgn
        s = float((D * c_vec).sum() / (var_x + 1e-12))
    t = mu_y - s * (R @ mu_x)
    return s, R, t


def irls_huber_sim3(
    X, Y,
    max_iter=10,
    delta_factor=1.345,
    tol=1e-6,
    init=None,
    delta_floor=1e-6,
    return_diag=False,
    base_w=None,
    sym_scale=None,
):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    N = X.shape[0]
    assert X.shape == Y.shape and X.shape[1] == 3

    if sym_scale is None:
        sym_scale = os.environ.get("UMEYAMA_SYM_SCALE", "0") != "0"
    if base_w is not None:
        base_w = np.asarray(base_w, dtype=np.float64)
        assert base_w.shape == (N,)

    if init is None:
        # the warm start is always one-sided: the symmetric variance is quadratically
        # sensitive to outliers, so a uniform-weight init can diverge. Only the final
        # estimate needs to be symmetric.
        s, R, t = weighted_umeyama(
            X, Y, np.ones(N) if base_w is None else base_w, sym_scale=False)
    else:
        s, R, t = init
        R = np.asarray(R, dtype=np.float64).copy()
        t = np.asarray(t, dtype=np.float64).reshape(3).copy()
        s = float(s)

    diag = {
        "n_iter": 0,
        "n_pts": N,
        "delta_history": [],
        "inlier_frac_history": [],
        "weight_sum_history": [],
        "init_s": s,
        "converged": False,
    }

    for it in range(max_iter):
        # Residuals
        Yhat = (s * (R @ X.T)).T + t  # (N, 3)
        e = Y - Yhat
        e_norm = np.linalg.norm(e, axis=1)

        # Robust scale of residuals via MAD
        med = float(np.median(e_norm))
        mad = float(np.median(np.abs(e_norm - med)))
        sigma = max(1.4826 * mad, delta_floor)
        delta = delta_factor * sigma

        # Huber weights
        w = np.where(e_norm <= delta, 1.0, delta / np.maximum(e_norm, 1e-12))
        if sym_scale:
            # the symmetric scale uses sum w||Yc||^2, quadratically sensitive to gross
            # outliers (Huber's linear tail is not enough) -> hard-reject beyond 3*delta.
            w = np.where(e_norm > 3.0 * delta, 0.0, w)
        if base_w is not None:
            w = w * base_w

        diag["delta_history"].append(delta)
        diag["inlier_frac_history"].append(float((e_norm <= delta).mean()))
        diag["weight_sum_history"].append(float(w.sum()))

        # Re-solve weighted Umeyama
        s_new, R_new, t_new = weighted_umeyama(X, Y, w, sym_scale=sym_scale)

        # Convergence
        ds = abs(s_new - s) / max(abs(s), 1e-9)
        dR = float(np.linalg.norm(R_new - R, "fro"))
        dt = float(np.linalg.norm(t_new - t)) / max(float(np.linalg.norm(t)), 1.0)
        change = ds + dR + dt

        s, R, t = s_new, R_new, t_new
        diag["n_iter"] = it + 1
        if change < tol:
            diag["converged"] = True
            break

    diag["final_s"] = s
    if return_diag:
        return s, R, t, diag
    return s, R, t


if __name__ == "__main__":
    # self-test: noise-free synthetic -> weighted_umeyama / irls_huber_sim3 exact recovery
    rng = np.random.RandomState(0)
    X = rng.randn(500, 3)
    s_true, t_true = 1.3, np.array([0.5, -0.2, 0.1])
    rv = np.array([0.05, 0.1, -0.03])
    from scipy.spatial.transform import Rotation as Rsp
    R_true = Rsp.from_rotvec(rv).as_matrix()
    Y = (s_true * (R_true @ X.T)).T + t_true + 0.001 * rng.randn(500, 3)

    for name, fn in [("weighted_umeyama", lambda X, Y: weighted_umeyama(X, Y, np.ones(len(X)))),
                     ("irls_huber_sim3", lambda X, Y: irls_huber_sim3(X, Y, max_iter=10, delta_factor=1.345))]:
        s, R, t = fn(X, Y)
        err = float(np.linalg.norm((s * (R @ X.T)).T + t - Y, axis=1).mean())
        print(f"{name:32s}  s={s:.4f}  ||t||={np.linalg.norm(t):.4f}  mean|err|={err:.6f}")
