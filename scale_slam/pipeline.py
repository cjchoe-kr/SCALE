import os
import sys
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))           # .../scale_slam/scale_slam
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))           # repository root
_VENDOR = os.path.join(_ROOT, "vendor")
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

import loop_utils.sim3utils as _sim3utils          # noqa: E402
from scale_slam.align import get_align_fn               # noqa: E402

DEFAULT_EXP_ROOT = "./runs"


def run(image_dir, config="configs/pi3_indoor.yaml", *,
        align_method="vox_aniso", ndt_vsize="adaptive", loop_pairs=None,
        exp_root=DEFAULT_EXP_ROOT, chunk_overlap=30, align_point_cap=8000,
        reuse_dump_dir=None, pi3_weights=None):
    """Run the front-end end-to-end. Returns save_dir (contains camera_poses.txt).

    Chunk alignment is plain sequential chaining; align_method selects the operator.
    """
    image_dir = os.path.abspath(image_dir)
    os.chdir(_ROOT)   # so relative config paths ("configs/..") resolve; save_dir is absolute

    # --- vendor orchestration env ---
    os.environ["CHUNK_OVERLAP"] = str(chunk_overlap)
    os.environ["ALIGN_POINT_CAP"] = str(align_point_cap)
    os.environ["STITCH_SKIP_PLY"] = "1"   # skip point-cloud .ply save (does not affect poses)
    # clear these so the dormant vendor stitch block stays off (sequential chaining only)
    for _k in ("GLOBAL_SIM3_STITCH", "GLOBAL_SIM3_STITCH_D", "GLOBAL_SIM3_STITCH_TAU", "GLOBAL_STITCH_EDGE_REJECT"):
        os.environ.pop(_k, None)
    # the align hook is the single operator entry point; clear any stale selection env
    os.environ.pop("USE_NDT_SIM3", None)
    os.environ.pop("USE_MV3_SIM3", None)
    if loop_pairs:
        os.environ["LOOP_PAIRS_FILE"] = loop_pairs
    else:
        os.environ.pop("LOOP_PAIRS_FILE", None)

    # --- align operator hook (None = native vendor robust IRLS) ---
    _sim3utils.set_scale_slam_align_fn(get_align_fn(align_method, ndt_vsize))

    # --- vendor pipeline ---
    from vggt_long_core import VGGT_Long, copy_file, warmup_numba
    from loop_utils.config_utils import load_config
    cfg = load_config(config)
    if pi3_weights:                       # override the backbone weights path (forward loader reads cfg)
        cfg["Weights"]["Pi3"] = pi3_weights
        os.environ["PI3_WEIGHTS"] = pi3_weights   # keep the loop-descriptor loader in sync
    ts = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    save_dir = os.path.join(exp_root, image_dir.replace("/", "_"), ts)
    os.makedirs(save_dir, exist_ok=True)
    copy_file(config, save_dir)
    if cfg["Model"]["align_method"] == "numba":
        warmup_numba()
    vl = VGGT_Long(image_dir, save_dir, cfg)
    # reuse chunk dumps from reuse_dump_dir via symlinks to skip the main forward (REUSE_FWD)
    if reuse_dump_dir:
        import glob as _glob
        for _f in _glob.glob(os.path.join(reuse_dump_dir, "chunk_*.npy")):
            _dst = os.path.join(vl.result_unaligned_dir, os.path.basename(_f))
            if not os.path.exists(_dst):
                os.symlink(_f, _dst)
        # the core integrity-checks each loop dump and re-forwards any truncated file (originals untouched)
        _loop_src = os.path.join(os.path.dirname(reuse_dump_dir), "_tmp_results_loop")
        if os.path.isdir(_loop_src):
            _nl = 0
            for _f in _glob.glob(os.path.join(_loop_src, "loop_*.npy")):
                _dst = os.path.join(vl.result_loop_dir, os.path.basename(_f))
                if not os.path.exists(_dst):
                    os.symlink(_f, _dst)
                    _nl += 1
            if _nl:
                print(f"[REUSE_FWD] symlinked {_nl} loop dumps (integrity checked at use time)")
        os.environ["REUSE_FWD"] = "1"
    else:
        os.environ.pop("REUSE_FWD", None)
    vl.run()
    vl.close()
    return save_dir
