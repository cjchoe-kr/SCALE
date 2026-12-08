# Backbone weights

SCALE adds no trained weights. Only the frozen backbone is needed. Weights are read from `./weights`; the paths are set in `configs/base.yaml`.

## Pi3 (default)

```bash
python tools/download_weights.py                       # writes ./weights/Pi3/model.safetensors
python tools/download_weights.py --repo <hf-repo-id>   # if the default repo id has changed
```

The script downloads the official Pi3 weights from the Hugging Face Hub. You can also download `model.safetensors` by hand from the official Pi3 release and place it at `./weights/Pi3/model.safetensors`.

Pi3 weights are needed for every backbone, because loop detection always runs the Pi3 encoder.

## VGGT (optional)

Download the checkpoint from the official VGGT release and place it at `./weights/model.pt` (key `Weights.VGGT` in `configs/base.yaml`). Then run with `--backbone vggt`.

## VGGT-Omega (optional)

Two things are needed, both from the official VGGT-Omega release (Hugging Face model `facebook/VGGT-Omega`, code `facebookresearch/vggt-omega`):

1. Checkpoint. Request access to the gated model on the Hugging Face Hub, download `vggt_omega_1b_512.pt`, and place it at `./weights/vggt_omega_1b_512.pt` (key `Weights.VGGTOmega` in `configs/base.yaml`).
2. Code. The model code is not included in this repository. Install the official package so that `import vggt_omega` works, or point to a checkout:

   ```bash
   export VGGT_OMEGA_ROOT=/path/to/vggt-omega
   ```

Then run with `--backbone vggtomega`.

## Layout

```
weights/
  Pi3/model.safetensors     Pi3 (default; needed for all backbones)
  model.pt                  VGGT (optional)
  vggt_omega_1b_512.pt      VGGT-Omega (optional)
```
