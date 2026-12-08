import numpy as np
import argparse

import os
import glob
import threading
import torch
from tqdm.auto import tqdm
import cv2
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import gc
import sys
import time  # stage wall-time instrumentation (print only)


current_dir = os.path.dirname(os.path.abspath(__file__))
base_models_path = os.path.join(current_dir, 'base_models')
if base_models_path not in sys.path:
    sys.path.append(base_models_path)

try:
    import onnxruntime
except ImportError:
    print("onnxruntime not found. Sky segmentation may not work.")

# SALAD/DBoW loop backend is lazy-imported at the use site below: when loop pairs
# are injected, these are never loaded, so LoopModels/LoopModelDBoW are not
# needed and the detector is not constructed.

from base_models.base_model import VGGTAdapter,Pi3Adapter,MapAnythingAdapter

import numpy as np

from loop_utils.sim3loop import Sim3LoopOptimizer
from loop_utils.sim3utils import *
from datetime import datetime

from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys

from loop_utils.config_utils import load_config
from pathlib import Path

def remove_duplicates(data_list):
    """
        data_list: [(67, (3386, 3406), 48, (2435, 2455)), ...]
    """
    seen = {} 
    result = []
    
    for item in data_list:
        if item[0] == item[2]:
            continue

        key = (item[0], item[2])
        
        if key not in seen.keys():
            seen[key] = True
            result.append(item)
    
    return result


def extract_p2_k_matrix(calib_path):
    """from calib.txt get K  (kitti)"""

    calib_path = Path(calib_path)
    if not calib_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {calib_path}")

    with open(calib_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('P2:'):
                values = line.split(':')[1].split()
                values = [float(v) for v in values]
                p2_matrix = np.array(values).reshape(3, 4)
                k_matrix = p2_matrix[:3, :3]
                return k_matrix, p2_matrix

    raise ValueError("P2 not found in calibration file")

class LongSeqResult:
    def __init__(self):
        self.combined_extrinsics = []
        self.combined_intrinsics = []
        self.combined_depth_maps = []
        self.combined_depth_confs = []
        self.combined_world_points = []
        self.combined_world_points_confs = []
        self.all_camera_poses = []
        self.all_camera_intrinsics = [] 

class VGGT_Long:
    def __init__(self, image_dir, save_dir, config):
        self.config = config

        self.chunk_size = self.config['Model']['chunk_size']
        self.overlap = self.config['Model']['overlap']

        # env CHUNK_OVERLAP: overrides self.overlap (chunk_size unchanged, so overlap
        # is isolated). If unset, exactly equals the baseline (no-op branch).
        # Enforces 0 < overlap < chunk_size.
        _b1_co = os.environ.get("CHUNK_OVERLAP", "")
        if _b1_co != "":
            _b1_co = int(_b1_co)
            if not (0 < _b1_co < self.chunk_size):
                raise ValueError(f"[CHUNK_OVERLAP env] {_b1_co} must be "
                                 f"in (0, chunk_size={self.chunk_size})")
            print(f"[CHUNK_OVERLAP env] overlap "
                  f"{self.overlap} -> {_b1_co} (chunk_size={self.chunk_size})")
            self.overlap = _b1_co

        self.seed = 42
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        self.sky_mask = False
        self.useDBoW = self.config['Model']['useDBoW']

        self.img_dir = image_dir
        self.img_list = None
        self.output_dir = save_dir

        self.result_unaligned_dir = os.path.join(save_dir, '_tmp_results_unaligned')
        self.result_aligned_dir = os.path.join(save_dir, '_tmp_results_aligned')
        self.result_loop_dir = os.path.join(save_dir, '_tmp_results_loop')
        self.pcd_dir = os.path.join(save_dir, 'pcd')
        os.makedirs(self.result_unaligned_dir, exist_ok=True)
        os.makedirs(self.result_aligned_dir, exist_ok=True)
        os.makedirs(self.result_loop_dir, exist_ok=True)
        os.makedirs(self.pcd_dir, exist_ok=True)
        
        self.all_camera_poses = []
        self.all_camera_intrinsics = [] 
        
        self.delete_temp_files = self.config['Model']['delete_temp_files']

        if self.config['Weights']['model'] == 'VGGT':
            self.model = VGGTAdapter(self.config)
        elif self.config['Weights']['model'] == 'VGGTOmega':   # [backbone ablation]
            from base_models.base_model import VGGTOmegaAdapter
            self.model = VGGTOmegaAdapter(self.config)
        elif self.config['Weights']['model'] == 'Pi3':
            self.model = Pi3Adapter(self.config)
        elif self.config['Weights']['model'] == 'Mapanything':
            self.model = MapAnythingAdapter(self.config)
        else:
            raise ValueError(f"Unsupported model: {self.config['Weights']['model']}. ")

        self.skyseg_session = None
        
        self.chunk_indices = None # [(begin_idx, end_idx), ...]

        self.loop_list = [] # e.g. [(1584, 139), ...]

        self.loop_optimizer = Sim3LoopOptimizer(self.config)

        self.sim3_list = [] # [(s [1,], R [3,3], T [3,]), ...]

        self.loop_sim3_list = [] # [(chunk_idx_a, chunk_idx_b, s [1,], R [3,3], T [3,]), ...]
        self._loop_all_dump = [] # offline PGO sweep: (a,b,s,R,t) for every accepted loop

        self.loop_predict_list = []

        self.loop_enable = self.config['Model']['loop_enable']

        # In inject mode (LOOP_PAIRS_FILE / ORACLE_LOOP_GT) the SALAD/DBoW detector
        #   is not constructed and get_loop_pairs uses the injected pairs; the
        #   original SALAD/DBoW path runs when nothing is injected.
        _scale_slam_inject = os.environ.get("LOOP_PAIRS_FILE", "") or os.environ.get("ORACLE_LOOP_GT", "")
        if self.loop_enable and not _scale_slam_inject:
            if self.useDBoW:
                from LoopModelDBoW.retrieval.retrieval_dbow import RetrievalDBOW  # lazy
                self.retrieval = RetrievalDBOW(config=self.config)
            else:
                from LoopModels.LoopModel import LoopDetector  # lazy
                loop_info_save_path = os.path.join(save_dir, "loop_closures.txt")
                self.loop_detector = LoopDetector(
                    image_dir=image_dir,
                    output=loop_info_save_path,
                    config=self.config
                )

        print('init done.')

    def get_loop_pairs(self):

        # If ORACLE_LOOP_GT is set, inject exact GT-based loop frame pairs instead of
        # SALAD/DBoW; everything else (process_loop_list, sorting, Sim3LoopOptimizer,
        # per-frame assembly) uses the native pipeline. Unset = original behavior.
        # If LOOP_PAIRS_FILE is set, inject the frame pairs (j i) produced by the
        # Loop detector directly; SALAD/DBoW is skipped, the rest is native.
        _vlp = os.environ.get("LOOP_PAIRS_FILE", "")
        if _vlp and os.path.exists(_vlp):
            self.loop_list = []
            for _ln in open(_vlp):
                _p = _ln.split()
                if len(_p) >= 2:
                    self.loop_list.append((int(_p[0]), int(_p[1])))
            print(f"[LOOP_PAIRS_FILE] {_vlp}: {len(self.loop_list)} pairs injected -- SALAD/DBoW skip")
            return

        _ogt = os.environ.get("ORACLE_LOOP_GT", "")
        if _ogt and os.path.exists(_ogt):
            import numpy as _np
            P = []
            for _ln in open(_ogt):
                _v = [float(x) for x in _ln.split()]
                if len(_v) >= 12:
                    P.append([_v[3], _v[7], _v[11]])
            P = _np.array(P)
            n = min(len(P), len(self.img_list))
            R = float(os.environ.get("ORACLE_LOOP_R", "1.0"))   # m
            TMIN = int(os.environ.get("ORACLE_LOOP_TMIN", "300"))  # frames
            CAP = int(os.environ.get("ORACLE_LOOP_CAP", "40"))
            # step / NMS radius are env-tunable (avoid undersampling). TMIN keeps a
            # genuine long baseline (avoids trivial near-diagonal pairs).
            STEP = int(os.environ.get("ORACLE_LOOP_STEP", str(max(1, TMIN // 3))))
            NMS = int(os.environ.get("ORACLE_LOOP_NMS", str(TMIN)))
            cand = []
            for a in range(0, n, STEP):
                for b in range(a + TMIN, n, STEP):
                    d = float(_np.linalg.norm(P[a] - P[b]))
                    if d < R:
                        cand.append((d, b, a))   # (dist, j, i) j>i
            cand.sort()
            picked, used = [], []
            for d, j, i in cand:
                if all(abs(j - pj) > NMS and abs(i - pi) > NMS
                       for pj, pi in used):
                    picked.append((j, i)); used.append((j, i))
                if len(picked) >= CAP:
                    break
            self.loop_list = picked
            print(f"[ORACLE_LOOP_GT] {_ogt}: {len(self.loop_list)} loop "
                  f"pairs (R={R}m TMIN={TMIN} CAP={CAP}), SALAD/DBoW skipped")
            return

        if self.useDBoW: # DBoW2
            for frame_id, img_path in tqdm(enumerate(self.img_list)):
                image_ori = np.array(Image.open(img_path))
                if len(image_ori.shape) == 2:
                    # gray to rgb
                    image_ori = cv2.cvtColor(image_ori, cv2.COLOR_GRAY2RGB)

                frame = image_ori # (height, width, 3)
                frame = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                self.retrieval(frame, frame_id)
                cands = self.retrieval.detect_loop(thresh=self.config['Loop']['DBoW']['thresh'], 
                                                   num_repeat=self.config['Loop']['DBoW']['num_repeat'])

                if cands is not None:
                    (i, j) = cands # e.g. cands = (812, 67)
                    self.retrieval.confirm_loop(i, j)
                    self.retrieval.found.clear()
                    self.loop_list.append(cands)

                self.retrieval.save_up_to(frame_id)

        else: # DNIO v2
            self.loop_detector.run()
            self.loop_list = self.loop_detector.get_loop_list()

    def _essential_filter_loop_list(self):
        """Filter loop_list by essential-matrix inlier ratio when env LOOP_ESS_THR
        is set (unset = no-op). K comes from self.model.k or env LOOP_ESS_K; with
        neither, warn and skip."""
        _thr_s = os.environ.get("LOOP_ESS_THR", "")
        if _thr_s == "" or not self.loop_list:
            return
        _thr = float(_thr_s)
        # --- obtain K ---
        K = getattr(self.model, "k", None)
        _ess_k = os.environ.get("LOOP_ESS_K", "")
        if K is None and _ess_k:
            try:
                fx, fy, cx, cy = [float(x) for x in _ess_k.split(",")]
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
            except Exception as _e:
                print(f"[LOOP_ESS_THR] LOOP_ESS_K parse fail: {_e}")
        if K is None:
            print(f"[LOOP_ESS_THR] no K (neither calib nor LOOP_ESS_K) -> skip essential filter "
                  f"(keeping loop_list of {len(self.loop_list)})")
            return
        try:
            from scale_slam.loop.essential import EssentialVerifier
        except Exception as _e:
            print(f"[LOOP_ESS_THR] essential import fail: {_e} -> skip")
            return
        ver = EssentialVerifier(np.asarray(K, np.float64))
        n_img = len(self.img_list)

        def _ratio(fa, fb):
            for _f in (fa, fb):
                if _f not in ver._fc:
                    if 0 <= _f < n_img:
                        _im = cv2.imread(self.img_list[_f], cv2.IMREAD_GRAYSCALE)
                        ver._fc[_f] = ver._sift.detectAndCompute(_im, None) if _im is not None else (None, None)
                    else:
                        ver._fc[_f] = (None, None)
            kpa, da = ver._fc[fa]; kpb, db = ver._fc[fb]
            from scale_slam.loop.essential import _sift_match_inlier
            return _sift_match_inlier(da, db, kpa, kpb, ver.K, ver.lowe, ver.ransac_thr, ver.ransac_prob)

        _kept = []
        for _pair in self.loop_list:
            _j, _i = int(_pair[0]), int(_pair[1])
            _r, _ng = _ratio(_j, _i)
            _keep = _r >= _thr
            print(f"[LOOP_ESS] loop frame ({_j},{_i}) inlier={_r:.3f} n={_ng} (thr={_thr}) "
                  f"{'keep' if _keep else 'DROP'}")
            if _keep:
                _kept.append(_pair)
        print(f"[LOOP_ESS_THR] essential filter: {len(self.loop_list)} -> {len(_kept)} loop "
              f"(thr={_thr}, dropped {len(self.loop_list) - len(_kept)})")
        self.loop_list = _kept

    @staticmethod
    def _npy_dump_valid(path):
        # Integrity check for REUSE_FWD dumps (chunk/loop): avoid reusing a truncated
        #   npy left behind by a killed run. An object-array npy is a pickle stream, so
        #   the last byte must be the STOP opcode (b'.'). On failure, re-forward and overwrite.
        try:
            if not os.path.exists(path) or os.path.getsize(path) < 1024 * 1024:
                return False
            with open(path, 'rb') as _fh:
                _fh.seek(-1, os.SEEK_END)
                return _fh.read(1) == b'.'
        except OSError:
            return False

    def process_single_chunk(self, range_1, chunk_idx=None, range_2=None, is_loop=False):
        # forward-skip: with REUSE_FWD, load an existing non-loop chunk dump instead of
        #   re-running inference (forward is deterministic, so reusing the same dump gives
        #   the same result; useful when only align/loop differ). Camera-pose registration
        #   is unchanged. (Loop co-forward reuse is handled on the caller side.)
        if (not is_loop) and (chunk_idx is not None) and (range_2 is None) and os.environ.get("REUSE_FWD"):
            _sp = os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx}.npy")
            # a truncated dump is not reused; re-forward instead (falls through below)
            if self._npy_dump_valid(_sp):
                _pred = np.load(_sp, allow_pickle=True).item()
                self.all_camera_poses.append((self.chunk_indices[chunk_idx], _pred['extrinsic']))
                self.all_camera_intrinsics.append((self.chunk_indices[chunk_idx], _pred['intrinsic']))
                return None

        start_idx, end_idx = range_1
        chunk_image_paths = self.img_list[start_idx:end_idx]
        if range_2 is not None:
            start_idx, end_idx = range_2
            chunk_image_paths += self.img_list[start_idx:end_idx]

        predictions = self.model.infer_chunk(chunk_image_paths)
        for key in predictions.keys():
            if isinstance(predictions[key], torch.Tensor):
                predictions[key] = predictions[key].cpu().numpy().squeeze(0)
        
        # Save predictions to disk instead of keeping in memory
        if is_loop:
            save_dir = self.result_loop_dir
            filename = f"loop_{range_1[0]}_{range_1[1]}_{range_2[0]}_{range_2[1]}.npy"
        else:
            if chunk_idx is None:
                raise ValueError("chunk_idx must be provided when is_loop is False")
            save_dir = self.result_unaligned_dir
            filename = f"chunk_{chunk_idx}.npy"
        
        save_path = os.path.join(save_dir, filename)
        # If save_path is a reuse symlink (e.g. re-forward after a truncated dump),
        #   remove the link and write a real file, so the original dump is not overwritten.
        if os.path.islink(save_path):
            os.unlink(save_path)

        if not is_loop and range_2 is None:
            extrinsics = predictions['extrinsic']
            intrinsics = predictions['intrinsic']
            chunk_range = self.chunk_indices[chunk_idx]
            self.all_camera_poses.append((chunk_range, extrinsics))
            self.all_camera_intrinsics.append((chunk_range, intrinsics))

        predictions['depth'] = np.squeeze(predictions['depth'])

        np.save(save_path, predictions)
        
        return predictions if is_loop or range_2 is not None else None

    def _load_unaligned_chunk_cached(self, chunk_idx):
        # [perf] bounded LRU for repeated align-stage loads of unaligned chunk dumps.
        #   The align stage re-reads each chunk dump several times (adjacent align + every loop
        #   edge touching it): fr3 profile read 149GB = 2.68x the 55.6GB written. The returned
        #   dict is READ-ONLY in the align stage (only slices are read; never mutated), so a
        #   shared cached object is bit-exact. Bounded (ALIGN_CHUNK_LRU, default 6) -> OOM-safe;
        #   ALIGN_CHUNK_LRU=0 bypasses the cache and uses the exact original np.load path.
        _max = int(os.environ.get("ALIGN_CHUNK_LRU", "6"))
        p = os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx}.npy")
        if _max <= 0:
            return np.load(p, allow_pickle=True).item()
        cache = getattr(self, "_chunk_lru", None)
        if cache is None:
            from collections import OrderedDict
            cache = self._chunk_lru = OrderedDict()
        d = cache.get(p)
        if d is not None:
            cache.move_to_end(p)
            return d
        d = np.load(p, allow_pickle=True).item()
        cache[p] = d
        while len(cache) > _max:
            cache.popitem(last=False)
        return d

    def process_long_sequence(self):
        if self.overlap >= self.chunk_size:
            raise ValueError(f"[SETTING ERROR] Overlap ({self.overlap}) must be less than chunk size ({self.chunk_size})")
        if len(self.img_list) <= self.chunk_size:
            num_chunks = 1
            self.chunk_indices = [(0, len(self.img_list))]
        else:
            step = self.chunk_size - self.overlap
            num_chunks = (len(self.img_list) - self.overlap + step - 1) // step
            self.chunk_indices = []
            for i in range(num_chunks):
                start_idx = i * step
                end_idx = min(start_idx + self.chunk_size, len(self.img_list))
                self.chunk_indices.append((start_idx, end_idx))

        # per-stage wall-time instrumentation (forward+save / align / loop+PGO / apply)
        self._stage_t = {}
        _t_fwd = time.perf_counter()

        for chunk_idx in range(len(self.chunk_indices)):
            print(f'[Progress]: {chunk_idx}/{len(self.chunk_indices)-1}')
            self.process_single_chunk(self.chunk_indices[chunk_idx], chunk_idx=chunk_idx)
            torch.cuda.empty_cache()


        if self.loop_enable:
            print('Loop SIM(3) estimating...')
            loop_results = process_loop_list(self.chunk_indices,
                                             self.loop_list,
                                             half_window = int(self.config['Model']['loop_chunk_size'] / 2))
            loop_results = remove_duplicates(loop_results)
            print(loop_results)
            # return e.g. (31, (1574, 1594), 2, (129, 149))
            for item in loop_results:
                # Do not accumulate loop predictions in RAM. (A long sequence with 734
                #   loops * 267MB each would keep ~191GB resident and trigger an OOM kill.)
                #   process_single_chunk already saves each prediction as an npy, so here we
                #   keep only the path and load one at a time when consumed (loop Sim3 stage).
                _loop_path = os.path.join(
                    self.result_loop_dir,
                    f"loop_{item[1][0]}_{item[1][1]}_{item[3][0]}_{item[3][1]}.npy")
                if os.environ.get("REUSE_FWD") and self._npy_dump_valid(_loop_path):
                    print(f"[REUSE_FWD] reuse loop dump: {os.path.basename(_loop_path)}")
                else:
                    self.process_single_chunk(item[1], range_2=item[3], is_loop=True)
                self.loop_predict_list.append((item, _loop_path))
                print(item)
        print(
            f"Processing {len(self.img_list)} images in {num_chunks} chunks of size {self.chunk_size} with {self.overlap} overlap")

        del self.model # Save GPU Memory
        torch.cuda.empty_cache()

        self._stage_t['forward_save'] = time.perf_counter() - _t_fwd
        _t_align = time.perf_counter()

        print("Aligning all the chunks...")
        for chunk_idx in range(len(self.chunk_indices)-1):

            print(f"Aligning {chunk_idx} and {chunk_idx+1} (Total {len(self.chunk_indices)-1})")
            chunk_data1 = self._load_unaligned_chunk_cached(chunk_idx)
            chunk_data2 = self._load_unaligned_chunk_cached(chunk_idx+1)

            ov = self.overlap
            point_map1 = chunk_data1['world_points'][-ov:]
            point_map2 = chunk_data2['world_points'][:ov]
            conf1 = chunk_data1['world_points_conf'][-ov:]
            conf2 = chunk_data2['world_points_conf'][:ov]

            mask = None
            if chunk_data1["mask"] is not None:
                mask1 = chunk_data1["mask"][-ov:]
                mask2 = chunk_data2["mask"][:ov]
                mask = mask1.squeeze() & mask2.squeeze()

            if self.config['Model']['Pointcloud_Save'].get('use_conf_filter', True):
                conf_threshold = min(np.median(conf1), np.median(conf2)) * 0.1
            else:
                conf_threshold = -1.0
            s, R, t = weighted_align_point_maps(point_map1,
                                                conf1,
                                                point_map2,
                                                conf2,
                                                mask,
                                                conf_threshold=conf_threshold,
                                                config=self.config,
                                                extr1=chunk_data1['extrinsic'][-ov:])  # aniso ray
            print("Estimated Scale:", s)
            print("Estimated Rotation:\n", R)
            print("Estimated Translation:", t)

            self.sim3_list.append((s, R, t))


        if self.loop_enable:
            for item in self.loop_predict_list:
                chunk_idx_a = item[0][0]
                chunk_idx_b = item[0][2]
                chunk_a_range = item[0][1]
                chunk_b_range = item[0][3]
                # lazy-load the loop prediction: item[1] = npy path. Only 1 loop + 2 chunks
                #   are resident per iteration and released on the next.
                loop_pred = np.load(item[1], allow_pickle=True).item()

                print('chunk_a align')
                point_map_loop = loop_pred['world_points'][:chunk_a_range[1] - chunk_a_range[0]]
                conf_loop = loop_pred['world_points_conf'][:chunk_a_range[1] - chunk_a_range[0]]
                chunk_a_rela_begin = chunk_a_range[0] - self.chunk_indices[chunk_idx_a][0]
                chunk_a_rela_end = chunk_a_rela_begin + chunk_a_range[1] - chunk_a_range[0]
                print(self.chunk_indices[chunk_idx_a])
                print(chunk_a_range)
                print(chunk_a_rela_begin, chunk_a_rela_end)
                chunk_data_a = self._load_unaligned_chunk_cached(chunk_idx_a)
                
                point_map_a = chunk_data_a['world_points'][chunk_a_rela_begin:chunk_a_rela_end]
                conf_a = chunk_data_a['world_points_conf'][chunk_a_rela_begin:chunk_a_rela_end]

                if self.config['Model']['Pointcloud_Save'].get('use_conf_filter', True):
                    conf_threshold = min(np.median(conf_a), np.median(conf_loop)) * 0.1
                else:
                    conf_threshold = -1.0
                mask = None
                if loop_pred['mask'] is not None:
                    mask_loop = loop_pred['mask'][:chunk_a_range[1] - chunk_a_range[0]]
                    mask_a = chunk_data_a['mask'][chunk_a_rela_begin:chunk_a_rela_end]
                    mask = mask_loop.squeeze() & mask_a.squeeze()
                s_a, R_a, t_a = weighted_align_point_maps(point_map_a,
                                                          conf_a,
                                                          point_map_loop,
                                                          conf_loop,
                                                          mask,
                                                          conf_threshold=conf_threshold,
                                                          config=self.config,
                                                          extr1=chunk_data_a['extrinsic'][chunk_a_rela_begin:chunk_a_rela_end])  # aniso ray
                print("Estimated Scale:", s_a)
                print("Estimated Rotation:\n", R_a)
                print("Estimated Translation:", t_a)

                print('chunk_a align')
                point_map_loop = loop_pred['world_points'][-chunk_b_range[1] + chunk_b_range[0]:]
                conf_loop = loop_pred['world_points_conf'][-chunk_b_range[1] + chunk_b_range[0]:]
                chunk_b_rela_begin = chunk_b_range[0] - self.chunk_indices[chunk_idx_b][0]
                chunk_b_rela_end = chunk_b_rela_begin + chunk_b_range[1] - chunk_b_range[0]
                print(self.chunk_indices[chunk_idx_b])
                print(chunk_b_range)
                print(chunk_b_rela_begin, chunk_b_rela_end)
                chunk_data_b = self._load_unaligned_chunk_cached(chunk_idx_b)
                
                point_map_b = chunk_data_b['world_points'][chunk_b_rela_begin:chunk_b_rela_end]
                conf_b = chunk_data_b['world_points_conf'][chunk_b_rela_begin:chunk_b_rela_end]

                if self.config['Model']['Pointcloud_Save'].get('use_conf_filter', True):
                    conf_threshold = min(np.median(conf_b), np.median(conf_loop)) * 0.1
                else:
                    conf_threshold = -1.0
                mask = None
                if loop_pred['mask'] is not None:
                    mask_loop = loop_pred['mask'][-chunk_b_range[1] + chunk_b_range[0]:]
                    mask_b = chunk_data_b['mask'][chunk_b_rela_begin:chunk_b_rela_end]
                    mask = mask_loop.squeeze() & mask_b.squeeze()
                s_b, R_b, t_b = weighted_align_point_maps(point_map_b,
                                                          conf_b,
                                                          point_map_loop,
                                                          conf_loop,
                                                          mask,
                                                          conf_threshold=conf_threshold,
                                                          config=self.config,
                                                          extr1=chunk_data_b['extrinsic'][chunk_b_rela_begin:chunk_b_rela_end])  # aniso ray
                print("Estimated Scale:", s_b)
                print("Estimated Rotation:\n", R_b)
                print("Estimated Translation:", t_b)

                print('a -> b SIM 3')
                s_ab, R_ab, t_ab = compute_sim3_ab((s_a, R_a, t_a), (s_b, R_b, t_b))
                print("Estimated Scale:", s_ab)
                print("Estimated Rotation:\n", R_ab)
                print("Estimated Translation:", t_ab)

                if os.environ.get("LOOP_PGO_DUMP"):
                    self._loop_all_dump.append((chunk_idx_a, chunk_idx_b, float(s_ab),
                                                np.asarray(R_ab, np.float64), np.asarray(t_ab, np.float64).reshape(3)))
                self.loop_sim3_list.append((chunk_idx_a, chunk_idx_b, (s_ab, R_ab, t_ab)))


        self._stage_t['align'] = time.perf_counter() - _t_align
        _t_pgo = time.perf_counter()

        # (KF/Lie prototype) -- additive dump of raw sequential chunk-pair Sim3 chain.
        try:
            import numpy as _np
            _s = _np.array([float(_x[0]) for _x in self.sim3_list], dtype=_np.float64)
            _R = _np.stack([_np.asarray(_x[1], dtype=_np.float64) for _x in self.sim3_list])
            _t = _np.stack([_np.asarray(_x[2], dtype=_np.float64).reshape(3) for _x in self.sim3_list])
            _np.savez(os.path.join(self.output_dir, 'sim3_list_raw.npz'), s=_s, R=_R, t=_t)
        except Exception as _e:
            print(f"[sim3 dump raw] skipped: {_e}")

        # LOOP_PGO_DUMP: pre-PGO chain + ALL loops (pre-geom-reject) + overlap + per-chunk
        #   extrinsics -> enables the offline PGO / back-end sweep without a forward re-run (env-gated).
        if os.environ.get("LOOP_PGO_DUMP") and self.loop_enable:
            try:
                import numpy as _np
                _ch_s = _np.array([float(x[0]) for x in self.sim3_list], _np.float64)
                _ch_R = _np.stack([_np.asarray(x[1], _np.float64) for x in self.sim3_list])
                _ch_t = _np.stack([_np.asarray(x[2], _np.float64).reshape(3) for x in self.sim3_list])
                _lij = _np.array([[d[0], d[1]] for d in self._loop_all_dump], _np.int64)
                _ls = _np.array([d[2] for d in self._loop_all_dump], _np.float64)
                _lR = _np.stack([d[3] for d in self._loop_all_dump]) if self._loop_all_dump else _np.zeros((0, 3, 3))
                _lt = _np.stack([d[4] for d in self._loop_all_dump]) if self._loop_all_dump else _np.zeros((0, 3))
                _cidx = _np.array([[a, b] for (a, b) in self.chunk_indices], _np.int64)
                _extr = _np.empty(len(self.all_camera_poses), object)
                _rng = _np.empty((len(self.all_camera_poses), 2), _np.int64)
                for _ii, (_r, _ex) in enumerate(self.all_camera_poses):
                    _rng[_ii] = [_r[0], _r[1]]; _extr[_ii] = _np.asarray(_ex, _np.float64)
                _np.savez(os.path.join(self.output_dir, 'loop_pgo_dump.npz'),
                          chain_s=_ch_s, chain_R=_ch_R, chain_t=_ch_t,
                          loop_ij=_lij, loop_s=_ls, loop_R=_lR, loop_t=_lt,
                          chunk_indices=_cidx, cam_ranges=_rng, cam_extr=_extr, n_img=len(self.img_list))
                print(f"[LOOP_PGO_DUMP] chain({len(self.sim3_list)}) + loops({len(self._loop_all_dump)}) "
                      f"+ {len(self.all_camera_poses)} chunk extr -> loop_pgo_dump.npz")
            except Exception as _e:
                print(f"[LOOP_PGO_DUMP] skipped: {_e}")

        if self.loop_enable:
            input_abs_poses = self.loop_optimizer.sequential_to_absolute_poses(self.sim3_list)
            self.sim3_list = self.loop_optimizer.optimize(self.sim3_list, self.loop_sim3_list)
            optimized_abs_poses = self.loop_optimizer.sequential_to_absolute_poses(self.sim3_list)
            try:
                import numpy as _np
                _s = _np.array([float(_x[0]) for _x in self.sim3_list], dtype=_np.float64)
                _R = _np.stack([_np.asarray(_x[1], dtype=_np.float64) for _x in self.sim3_list])
                _t = _np.stack([_np.asarray(_x[2], dtype=_np.float64).reshape(3) for _x in self.sim3_list])
                _np.savez(os.path.join(self.output_dir, 'sim3_list_opt.npz'), s=_s, R=_R, t=_t)
            except Exception as _e:
                print(f"[sim3 dump opt] skipped: {_e}")

            def extract_xyz(pose_tensor):
                poses = pose_tensor.cpu().numpy()
                return poses[:, 0], poses[:, 1], poses[:, 2]
            
            x0, _, y0 = extract_xyz(input_abs_poses)
            x1, _, y1 = extract_xyz(optimized_abs_poses)

            # Visual in png format
            plt.figure(figsize=(8, 6))
            plt.plot(x0, y0, 'o--', alpha=0.45, label='Before Optimization')
            plt.plot(x1, y1, 'o-', label='After Optimization')
            for i, j, _ in self.loop_sim3_list:
                plt.plot([x0[i], x0[j]], [y0[i], y0[j]], 'r--', alpha=0.25, label='Loop (Before)' if i == 5 else "")
                plt.plot([x1[i], x1[j]], [y1[i], y1[j]], 'g-', alpha=0.35, label='Loop (After)' if i == 5 else "")
            plt.gca().set_aspect('equal')
            plt.title("Sim3 Loop Closure Optimization")
            plt.xlabel("x")
            plt.ylabel("z")
            plt.legend()
            plt.grid(True)
            plt.axis("equal")
            save_path = os.path.join(self.output_dir, 'sim3_opt_result.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        self._stage_t['loop_pgo'] = time.perf_counter() - _t_pgo
        _t_apply = time.perf_counter()

        print('Apply alignment')
        # env STITCH_SKIP_PLY: skip saving the dense per-chunk/combined PLY (saves memory
        #   and time; irrelevant to ATE/pose output). Unset = original behavior.
        _skip_ply = bool(os.environ.get("STITCH_SKIP_PLY"))
        self.sim3_list = accumulate_sim3_transforms(self.sim3_list)
        for chunk_idx in range(len(self.chunk_indices) - 1):
            if _skip_ply:
                break   # when PLY is skipped, the apply loop (world_points transform + aligned npy) is only for the point cloud; camera_poses are computed by save_camera_poses from sim3_list + extrinsics.
            print(f'Applying {chunk_idx + 1} -> {chunk_idx} (Total {len(self.chunk_indices) - 1})')
            s, R, t = self.sim3_list[chunk_idx]


            chunk_data = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx + 1}.npy"),
                                     allow_pickle=True).item()

            chunk_data['world_points'] = apply_sim3_direct(chunk_data['world_points'], s, R, t)


            aligned_path = os.path.join(self.result_aligned_dir, f"chunk_{chunk_idx + 1}.npy")
            np.save(aligned_path, chunk_data)

            if chunk_idx == 0:

                chunk_data_first = np.load(os.path.join(self.result_unaligned_dir, f"chunk_0.npy"),
                                               allow_pickle=True).item()

                np.save(os.path.join(self.result_aligned_dir, "chunk_0.npy"), chunk_data_first)

                if not _skip_ply:
                    points_first = chunk_data_first['world_points'].reshape(-1, 3)
                    colors_first = (chunk_data_first['images'].transpose(0, 2, 3, 1).reshape(-1, 3) * 255).astype(np.uint8)
                    confs_first = chunk_data_first['world_points_conf'].reshape(-1)
                    ply_path_first = os.path.join(self.pcd_dir, f'0_pcd.ply')
                    save_confident_pointcloud_batch(
                        points=points_first,  # shape: (H, W, 3)
                        colors=colors_first,  # shape: (H, W, 3)
                        confs=confs_first,  # shape: (H, W)
                        output_path=ply_path_first,
                        conf_threshold=(np.mean(confs_first) * self.config['Model']['Pointcloud_Save']['conf_threshold_coef']
                            if self.config['Model']['Pointcloud_Save'].get('use_conf_filter', True) else -1.0),
                        sample_ratio=self.config['Model']['Pointcloud_Save']['sample_ratio']
                    )


            if not _skip_ply:
                aligned_chunk_data = np.load(os.path.join(self.result_aligned_dir, f"chunk_{chunk_idx+1}.npy"),
                                                 allow_pickle=True).item() if chunk_idx > 0 else chunk_data_first

                points = aligned_chunk_data['world_points'].reshape(-1, 3)
                colors = (aligned_chunk_data['images'].transpose(0, 2, 3, 1).reshape(-1, 3) * 255).astype(np.uint8)
                confs = aligned_chunk_data['world_points_conf'].reshape(-1)
                ply_path = os.path.join(self.pcd_dir, f'{chunk_idx + 1}_pcd.ply')
                save_confident_pointcloud_batch(
                    points=points,  # shape: (H, W, 3)
                    colors=colors,  # shape: (H, W, 3)
                    confs=confs,  # shape: (H, W)
                    output_path=ply_path,
                    conf_threshold=(np.mean(confs) * self.config['Model']['Pointcloud_Save']['conf_threshold_coef']
                        if self.config['Model']['Pointcloud_Save'].get('use_conf_filter', True) else -1.0),
                    sample_ratio=self.config['Model']['Pointcloud_Save']['sample_ratio']
                )

        self.save_camera_poses()

        self._stage_t['apply_ply_save'] = time.perf_counter() - _t_apply
        # per-stage wall-time + peak GPU mem summary (print/dump)
        try:
            _peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        except Exception:
            _peak_gb = -1.0
        _nimg = len(self.img_list)
        _tot = sum(self._stage_t.values())
        self._stage_t['total'] = _tot
        self._stage_t['n_frames'] = _nimg
        self._stage_t['total_fps'] = (_nimg / _tot) if _tot > 0 else 0.0
        self._stage_t['peak_gpu_gb'] = _peak_gb
        self._stage_t['align_point_cap'] = os.environ.get("ALIGN_POINT_CAP", "")
        print("\n===== [STAGE TIMING] =====")
        for _k in ('forward_save', 'align', 'loop_pgo', 'apply_ply_save', 'total'):
            print(f"  {_k:>16}: {self._stage_t[_k]:9.2f} s")
        print(f"  {'n_frames':>16}: {_nimg}")
        print(f"  {'total_fps':>16}: {self._stage_t['total_fps']:9.4f}")
        print(f"  {'peak_gpu_gb':>16}: {_peak_gb:9.3f}")
        print(f"  {'ALIGN_POINT_CAP':>16}: '{self._stage_t['align_point_cap']}'")
        try:
            import json as _json
            with open(os.path.join(self.output_dir, 'stage_timing.json'), 'w') as _fh:
                _json.dump({_k: (float(_v) if isinstance(_v, (int, float)) else _v)
                            for _k, _v in self._stage_t.items()}, _fh, indent=2)
        except Exception as _e:
            print(f"[stage timing dump] skipped: {_e}")
        print("=================================\n")

        print('Done.')

    def run(self):
        print(f"Loading images from {self.img_dir}...")
        self.img_list = sorted(glob.glob(os.path.join(self.img_dir, "*.jpg")) +
                               glob.glob(os.path.join(self.img_dir, "*.png")))
        # print(self.img_list)
        if len(self.img_list) == 0:
            raise ValueError(f"[DIR EMPTY] No images found in {self.img_dir}!")
        print(f"Found {len(self.img_list)} images")

        if self.loop_enable:
            self.get_loop_pairs()

            if self.useDBoW:
                self.retrieval.close()  # Save CPU Memory
                gc.collect()
            elif hasattr(self, 'loop_detector'):   # in pair-inject mode the detector is not created -> skip
                del self.loop_detector  # Save GPU Memory
        torch.cuda.empty_cache()
        print('Loading model...')
        self.model.load()

        if self.config['Model']['calib']:
            calib_path = Path(self.img_dir).parent / 'calib.txt'
            k, p2_matrix = extract_p2_k_matrix(calib_path)
            self.model.k = k

        # essential loop filter (env LOOP_ESS_THR), applied after K (calib/LOOP_ESS_K) is
        #   obtained. Off (unset) = no-op. Optional CPU pre-filter.
        if self.loop_enable:
            self._essential_filter_loop_list()

        self.process_long_sequence()

    def save_camera_poses(self):
        '''
        Save camera poses from all chunks to txt and ply files
        - txt file: Each line contains a 4x4 C2W matrix flattened into 16 numbers
        - ply file: Camera poses visualized as points with different colors for each chunk
        '''
        chunk_colors = [
            [255, 0, 0],  # Red
            [0, 255, 0],  # Green
            [0, 0, 255],  # Blue
            [255, 255, 0],  # Yellow
            [255, 0, 255],  # Magenta
            [0, 255, 255],  # Cyan
            [128, 0, 0],  # Dark Red
            [0, 128, 0],  # Dark Green
            [0, 0, 128],  # Dark Blue
            [128, 128, 0],  # Olive
        ]
        print("Saving all camera poses to txt file...")

        all_poses = [None] * len(self.img_list)
        all_intrinsics = [None] * len(self.img_list)

        first_chunk_range, first_chunk_extrinsics = self.all_camera_poses[0]
        _, first_chunk_intrinsics = self.all_camera_intrinsics[0]
        for i, idx in enumerate(range(first_chunk_range[0], first_chunk_range[1])):
            c2w = first_chunk_extrinsics[i]
            all_poses[idx] = c2w
            if first_chunk_intrinsics is not None:
                all_intrinsics[idx] = first_chunk_intrinsics[i]

        for chunk_idx in range(1, len(self.all_camera_poses)):
            chunk_range, chunk_extrinsics = self.all_camera_poses[chunk_idx]
            _, chunk_intrinsics = self.all_camera_intrinsics[chunk_idx]
            s, R, t = self.sim3_list[
                chunk_idx - 1]  # When call self.save_camera_poses(), all the sim3 are aligned to the first chunk.

            S = np.eye(4)
            S[:3, :3] = s * R
            S[:3, 3] = t

            for i, idx in enumerate(range(chunk_range[0], chunk_range[1])):
                c2w = chunk_extrinsics[i]  #

                transformed_c2w = S @ c2w  # Be aware of the left multiplication!
                transformed_c2w[:3, :3] /= s  # Normalize rotation

                all_poses[idx] = transformed_c2w
                if chunk_intrinsics is not None:
                    all_intrinsics[idx] = chunk_intrinsics[i]

        poses_path = os.path.join(self.output_dir, 'camera_poses.txt')
        with open(poses_path, 'w') as f:
            for pose in all_poses:
                flat_pose = pose.flatten()
                f.write(' '.join([str(x) for x in flat_pose]) + '\n')

        print(f"Camera poses saved to {poses_path}")
        if all_intrinsics[0] is not None:
            intrinsics_path = os.path.join(self.output_dir, 'intrinsic.txt')
            with open(intrinsics_path, 'w') as f:
                for intrinsic in all_intrinsics:
                    fx = intrinsic[0, 0]
                    fy = intrinsic[1, 1]
                    cx = intrinsic[0, 2]
                    cy = intrinsic[1, 2]
                    f.write(f'{fx} {fy} {cx} {cy}\n')
            print(f"Camera intrinsics saved to {intrinsics_path}")

        ply_path = os.path.join(self.output_dir, 'camera_poses.ply')
        with open(ply_path, 'w') as f:
            # Write PLY header
            f.write('ply\n')
            f.write('format ascii 1.0\n')
            f.write(f'element vertex {len(all_poses)}\n')
            f.write('property float x\n')
            f.write('property float y\n')
            f.write('property float z\n')
            f.write('property uchar red\n')
            f.write('property uchar green\n')
            f.write('property uchar blue\n')
            f.write('end_header\n')

            color = chunk_colors[0]
            for pose in all_poses:
                position = pose[:3, 3]
                f.write(f'{position[0]} {position[1]} {position[2]} {color[0]} {color[1]} {color[2]}\n')

        print(f"Camera poses visualization saved to {ply_path}")

    def close(self):
        '''
            Clean up temporary files and calculate reclaimed disk space.
            
            This method deletes all temporary files generated during processing from three directories:
            - Unaligned results
            - Aligned results
            - Loop results
            
            ~50 GiB for 4500-frame KITTI 00, 
            ~35 GiB for 2700-frame KITTI 05, 
            or ~5 GiB for 300-frame short seq.
        '''
        if not self.delete_temp_files:
            return
        
        total_space = 0

        print(f'Deleting the temp files under {self.result_unaligned_dir}')
        for filename in os.listdir(self.result_unaligned_dir):
            file_path = os.path.join(self.result_unaligned_dir, filename)
            if os.path.isfile(file_path):
                total_space += os.path.getsize(file_path)
                os.remove(file_path)

        print(f'Deleting the temp files under {self.result_aligned_dir}')
        for filename in os.listdir(self.result_aligned_dir):
            file_path = os.path.join(self.result_aligned_dir, filename)
            if os.path.isfile(file_path):
                total_space += os.path.getsize(file_path)
                os.remove(file_path)

        print(f'Deleting the temp files under {self.result_loop_dir}')
        for filename in os.listdir(self.result_loop_dir):
            file_path = os.path.join(self.result_loop_dir, filename)
            if os.path.isfile(file_path):
                total_space += os.path.getsize(file_path)
                os.remove(file_path)
        print('Deleting temp files done.')

        print(f"Saved disk space: {total_space/1024/1024/1024:.4f} GiB")


import shutil
def copy_file(src_path, dst_dir):
    try:
        os.makedirs(dst_dir, exist_ok=True)
        
        dst_path = os.path.join(dst_dir, os.path.basename(src_path))
        
        shutil.copy2(src_path, dst_path)
        print(f"config yaml file has been copied to: {dst_path}")
        return dst_path
        
    except FileNotFoundError:
        print("File Not Found")
    except PermissionError:
        print("Permission Error")
    except Exception as e:
        print(f"Copy Error: {e}")

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='VGGT-Long')
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Image path')
    parser.add_argument('--config', type=str, required=False, default='./configs/base_config.yaml',
                        help='config path')
    args = parser.parse_args()

    config = load_config(args.config)

    image_dir = args.image_dir
    path = image_dir.split("/")
    current_datetime = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    exp_dir = './exps'

    save_dir = os.path.join(
            exp_dir, image_dir.replace("/", "_"), current_datetime
        )
    
    # save_dir = os.path.join(
    #     exp_dir, path[-3] + "_" + path[-2] + "_" + path[-1], current_datetime
    # )

    if not os.path.exists(save_dir): 
        os.makedirs(save_dir)
        print(f'The exp will be saved under dir: {save_dir}')
        copy_file(args.config, save_dir)

    if config['Model']['align_method'] == 'numba':
        warmup_numba()

    vggt_long = VGGT_Long(image_dir, save_dir, config)
    vggt_long.run()
    vggt_long.close()

    del vggt_long
    torch.cuda.empty_cache()
    gc.collect()

    if not os.environ.get("STITCH_SKIP_PLY"):
        all_ply_path = os.path.join(save_dir, f'pcd/combined_pcd.ply')
        input_dir = os.path.join(save_dir, f'pcd')
        print("Saving all the point clouds")
        merge_ply_files(input_dir, all_ply_path)
    print('All done.')
    sys.exit()