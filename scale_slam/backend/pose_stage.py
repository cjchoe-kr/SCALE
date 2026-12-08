"""Consistency gate + gated Sim(3) pose-graph optimization. Loop edges are gated
by their translation misclosure against the scale-corrected chain; the survivors
are passed to a full Sim(3) PGO.
"""
import contextlib
import io
import os
import sys

import numpy as np

_VENDOR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "vendor"))
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

from loop_utils.sim3loop import Sim3LoopOptimizer                    # noqa: E402
from loop_utils.sim3utils import accumulate_sim3_transforms          # noqa: E402

# The optimizer uses the C++ solver when the sim3solve extension is available,
# and falls back to the pure-python solver otherwise (identical result).
_OPT_CFG = {"Loop": {"SIM3_Optimizer": {"lang_version": "cpp",
                                        "max_iterations": 30, "lambda_init": "1e-6"}}}


def chain_list(D):
    return [(float(D["chain_s"][i]), D["chain_R"][i], D["chain_t"][i])
            for i in range(len(D["chain_s"]))]


def loop_list(D, mask):
    """mask: bool array over all loops (loop_ij order) -> [(a, b, (s, R, t)), ...]."""
    out = []
    for i in range(len(D["loop_ij"])):
        if mask[i]:
            a, b = int(D["loop_ij"][i][0]), int(D["loop_ij"][i][1])
            out.append((a, b, (float(D["loop_s"][i]), D["loop_R"][i], D["loop_t"][i])))
    return out


def post_scale_gate(D, chain_rel, gate_k):
    """Translation-misclosure gate on the scale-corrected chain.

    For every loop edge, predict the relative translation from the chain and
    compare with the measured loop translation. Keep edges whose misclosure is
    below gate_k * median. Returns (mask, misclosures, threshold).
    """
    acc = [(1.0, np.eye(3), np.zeros(3))] + list(accumulate_sim3_transforms(chain_rel))
    tmis = []
    for (a, b), t_ab, R_ab, s_ab in zip(D["loop_ij"], D["loop_t"], D["loop_R"], D["loop_s"]):
        a, b = int(a), int(b)
        sa, Ra, ta = acc[a]
        sb, Rb, tb = acc[b]
        t_pred = (1.0 / sb) * (Rb.T @ (ta - tb))
        tmis.append(float(np.linalg.norm(np.asarray(t_ab).reshape(3) - t_pred)))
    tmis = np.array(tmis)
    thr = gate_k * np.median(tmis)
    return tmis < thr, tmis, thr


def run_pgo(D, mask):
    opt = Sim3LoopOptimizer(_OPT_CFG)
    chain = chain_list(D)
    loops = loop_list(D, mask)
    if not loops:
        return chain
    with contextlib.redirect_stdout(io.StringIO()):
        return opt.optimize(chain, loops, max_iterations=30, lambda_init=1e-6)
