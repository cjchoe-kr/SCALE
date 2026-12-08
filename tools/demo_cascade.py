#!/usr/bin/env python
import argparse
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from scale_slam.backend import run_cascade, assemble_poses, write_camera_poses  # noqa: E402
from scale_slam.eval.ate import ate, rpe                                        # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True, help="loop_pgo_dump.npz")
    ap.add_argument("--gt", default=None, help="ground-truth poses (KITTI format) for ATE/RPE")
    ap.add_argument("--out", default="runs/cascade_demo", help="output directory")
    args = ap.parse_args()

    z = np.load(args.dump, allow_pickle=True)
    D = {k: z[k] for k in z.files}
    n = len(D["chain_s"]) + 1
    native = [(float(D["chain_s"][i]), D["chain_R"][i], D["chain_t"][i]) for i in range(n - 1)]

    final_chain, _native, info = run_cascade(D)
    print(f"chunks={info['n_chunk']}  loops={info['n_loop']}")
    print(f"decision: {info['decision']}")

    os.makedirs(args.out, exist_ok=True)
    pose_file = os.path.join(args.out, "camera_poses.txt")
    write_camera_poses(assemble_poses(final_chain, D), pose_file)
    print(f"trajectory -> {pose_file}")

    if args.gt:
        write_camera_poses(assemble_poses(native, D), os.path.join(args.out, "native_poses.txt"))
        a_native = ate(os.path.join(args.out, "native_poses.txt"), args.gt)["ate_m"]
        a_final = ate(pose_file, args.gt)["ate_m"]
        r = rpe(pose_file, args.gt)
        print(f"ATE: native {a_native:.4f} m -> cascade {a_final:.4f} m "
              f"({(a_final / a_native - 1) * 100:+.1f}%)")
        print(f"RPE: {r['rpe_trans_m']:.4f} m / {r['rpe_rot_deg']:.4f} deg")


if __name__ == "__main__":
    main()
