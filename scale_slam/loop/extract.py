import argparse
import time
import numpy as np
import torch

from .voxel_desc import desc_voxel_dino, patch_3d, voxel_centers
from ..common.chunks import load_pi3, list_chunks


@torch.no_grad()
def extract(chunk_dir, model, device, step, batch=4, dtype=torch.bfloat16,
            vox_nbin=6, vox_proj=128):
    files = list_chunks(chunk_dir)
    sg_list, occ_list, fr_list = [], [], []
    seen = set(); ph = pw = None; C = None
    t0 = time.time()
    for ci, f in enumerate(files):
        d = np.load(f, allow_pickle=True).item()
        im = d["images"]; wp = d["world_points"]; cf = d["world_points_conf"]; ext = d["extrinsic"]
        N = im.shape[0]; base = ci * step
        new_los = [lo for lo in range(N) if (base + lo) not in seen]
        for lo in new_los:
            seen.add(base + lo)
        if ph is None and new_los:
            H, W = im.shape[-2:]; ph, pw = H // 14, W // 14
        for bs in range(0, len(new_los), batch):
            bl = new_los[bs:bs + batch]
            imgs = np.stack([im[lo] for lo in bl])
            x = torch.from_numpy(imgs).to(device)
            with torch.cuda.amp.autocast(dtype=dtype):
                enc = model.encoder(x, is_training=True)   # Pi3 DINOv2 encoder (encoder-only)
            pt = enc["x_norm_patchtokens"].float().cpu().numpy()  # [b, P, C]
            if C is None:
                C = pt.shape[-1]
            for bi, lo in enumerate(bl):
                tok = pt[bi]
                loc, w = patch_3d(wp[lo], cf[lo], ext[lo], ph, pw)
                if loc.shape[0] != tok.shape[0]:    # safety
                    loc = np.zeros((tok.shape[0], 3), np.float32)
                    w = np.ones(tok.shape[0], np.float32)
                vf, occ = desc_voxel_dino(loc, tok, w, n_bin=vox_nbin, proj_dim=vox_proj)
                sg_list.append(vf); occ_list.append(occ); fr_list.append(base + lo)
            del x, pt
        del d
    torch.cuda.empty_cache()
    fr = np.array(fr_list, np.int64); order = np.argsort(fr, kind="stable")
    frames = fr[order]
    nv = vox_nbin ** 3
    sg = np.stack(sg_list)[order].reshape(len(frames), nv, vox_proj)
    occ = np.stack(occ_list)[order]
    ctr = voxel_centers(n_bin=vox_nbin)
    print(f"  extract: {len(frames)} frames, {time.time()-t0:.1f}s")
    return sg, occ, ctr, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk_dir", required=True, help="_tmp_results_unaligned (chunk_*.npy)")
    ap.add_argument("--out", required=True, help="output voxel_cache npz path")
    ap.add_argument("--step", type=int, required=True, help="chunk step = chunk_size - overlap")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    model = load_pi3(device)
    sg, occ, ctr, frames = extract(args.chunk_dir, model, device, args.step)
    np.savez_compressed(args.out, sg=sg.astype(np.float16), occ=occ.astype(np.float16),
                        centers=ctr, frames=frames.astype(np.int64),
                        nv=np.int64(len(ctr)), d=np.int64(sg.shape[-1]))
    print(f"[extract] {len(frames)} frames -> {args.out}  sg{sg.shape} occ{occ.shape}")


if __name__ == "__main__":
    main()
