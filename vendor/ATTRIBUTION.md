# Attribution for vendored code

The `vendor/` directory contains code adapted from **VGGT-Long**, kept close to
the original. Only the core we rely on is included (chunk-wise forward, chaining,
loop pose-graph optimization, and the Pi3 / VGGT backbones); the parts we do not
use (DINOv2 place recognition, DBoW2, DPRetrieval, the SALAD/DBoW loop models,
and the fast-loop C++ path) are dropped.

- **License**: see `vendor/LICENSE.txt` (VGGT-Long's original license).

## Changes from the original

The pipeline logic (forward, chaining, pose-graph optimization, pose assembly) follows
the original. The changes are listed below; each option is off unless stated.

1. `vggt_long_core.py`:
   - The SALAD/DBoW loop-model imports are lazy (moved to their use sites), and the
     detector is not built when loop pairs are injected through `LOOP_PAIRS_FILE`.
   - Chunk dumps of an earlier run can be reused instead of running the forward pass
     again (`REUSE_FWD`); each dump is checked before use.
   - The chunk chain and all loop edges before pose-graph optimization can be saved
     to `loop_pgo_dump.npz` (`LOOP_PGO_DUMP`). The back-end in `scale_slam/backend`
     runs on this file.
   - Environment options: chunk overlap (`CHUNK_OVERLAP`), skipping the PLY export
     (`STITCH_SKIP_PLY`), a bounded cache of loaded chunks (`ALIGN_CHUNK_LRU`, on by
     default), an essential-matrix filter on loop pairs (`LOOP_ESS_THR`), and a
     diagnostic mode that takes loop pairs from ground truth (`ORACLE_LOOP_GT`).
     `run_slam.py` does not use the last two.
2. `loop_utils/sim3utils.py`:
   - The chunk-pair Sim(3) estimation exposes an alignment hook
     (`set_scale_slam_align_fn`), so the front-end can supply its own chunk
     alignment operator.
   - The correspondences can be subsampled before the estimate (`ALIGN_POINT_CAP`).
3. `base_models/base_model.py`: an adapter for VGGT-Omega is added.
4. `base_models/pi3/utils/basic.py`: images are loaded with several workers
   (`IMG_LOAD_WORKERS`).
5. The rest (`sim3loop.py`, `config_utils.py`, `fastloop/`, and the model code under
   `base_models/pi3/` and `base_models/vggt/`) is copied as-is.

## Components

- `base_models/pi3/`: Pi3 model (official code); its license is `base_models/pi3/LICENSE`.
- `base_models/vggt/`: VGGT backbone (official code).
- `fastloop/`: pure-python sparse solver used by the Sim(3) pose-graph optimizer
  when the compiled `sim3solve` extension is not installed.
