#!/usr/bin/env python
import argparse
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="yyfz233/Pi3",
                    help="Hugging Face repo id for the Pi3 weights")
    ap.add_argument("--filename", default="model.safetensors")
    ap.add_argument("--out", default="./weights/Pi3/model.safetensors")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"Downloading {args.repo}/{args.filename} ...")
    path = hf_hub_download(repo_id=args.repo, filename=args.filename)
    shutil.copy(path, args.out)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
