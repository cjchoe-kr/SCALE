import os
import sys
from pathlib import Path

_VENDOR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "vendor"))
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

DEFAULT_PI3_WEIGHTS = "./weights/Pi3/model.safetensors"


def load_pi3(device, weights=None):
    from safetensors.torch import load_file
    from base_models.pi3.models.pi3 import Pi3
    w = weights or os.environ.get("PI3_WEIGHTS", DEFAULT_PI3_WEIGHTS)
    print(f"  Loading Pi3 from {w} ...")
    model = Pi3()
    state = load_file(w)
    model.load_state_dict(state, strict=True)
    return model.to(device=device).eval()


def list_chunks(chunk_dir):
    """Return chunk_*.npy files sorted by chunk index."""
    return sorted(Path(chunk_dir).glob("chunk_*.npy"),
                  key=lambda p: int(p.stem.split("_")[1]))
