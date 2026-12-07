"""
Download raw TB datasets into data/raw/<dataset_name>/.

Works locally and on Kaggle. Idempotent: skips a download if the target
folder already looks populated.

Usage:
    python -m src.data.download --dataset all
    python -m src.data.download --dataset tbx11k
    python -m src.data.download --dataset montgomery_shenzhen
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import gdown
import requests

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

# ---------------------------------------------------------------- TBX11K
# Official Google Drive file from https://github.com/yun-liu/Tuberculosis
TBX11K_GDRIVE_ID = "1r-oNYTPiPCOUzSjChjCIYTdkjBTugqxR"
TBX11K_ZIP = RAW / "tbx11k" / "TBX11K.zip"
TBX11K_DIR = RAW / "tbx11k"

# ------------------------------------------------- Montgomery + Shenzhen
# Public NLM/Open-i zips
MS_SOURCES = {
    "montgomery": "https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip",
    "shenzhen":   "https://huggingface.co/datasets/Famatsu123/montgomery-shenzhen-tuberculosis-cxr/resolve/main/ChinaSet_AllFiles.zip",
}
MS_DIR = RAW / "montgomery_shenzhen"


def _already_there(path: Path, marker: str) -> bool:
    """Return True if `marker` exists anywhere under `path`."""
    return path.exists() and any(path.rglob(marker))


def download_tbx11k() -> None:
    if _already_there(TBX11K_DIR, "*.png"):
        print(f"[skip] TBX11K already present: {TBX11K_DIR}")
        return
    TBX11K_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[tbx11k] downloading zip -> {TBX11K_ZIP}")
    gdown.download(id=TBX11K_GDRIVE_ID, output=str(TBX11K_ZIP), quiet=False)
    print("[tbx11k] extracting ...")
    with zipfile.ZipFile(TBX11K_ZIP) as zf:
        zf.extractall(TBX11K_DIR)
    TBX11K_ZIP.unlink(missing_ok=True)
    print(f"[tbx11k] done -> {TBX11K_DIR}")


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    print(f"  saved {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")


def download_montgomery_shenzhen() -> None:
    MS_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in MS_SOURCES.items():
        target_dir = MS_DIR / name
        marker = "*.png"
        if _already_there(target_dir, marker):
            print(f"[skip] {name} already present: {target_dir}")
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        zip_path = MS_DIR / f"{name}.zip"
        print(f"[{name}] downloading ...")
        try:
            _download_file(url, zip_path)
        except Exception as e:
            print(f"[{name}] download failed: {e}", file=sys.stderr)
            print(f"        Manual fallback: {url}", file=sys.stderr)
            continue
        print(f"[{name}] extracting ...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target_dir)
        zip_path.unlink(missing_ok=True)
        print(f"[{name}] done -> {target_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        choices=["all", "tbx11k", "montgomery_shenzhen"],
        default="all",
    )
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("all", "tbx11k"):
        download_tbx11k()
    if args.dataset in ("all", "montgomery_shenzhen"):
        download_montgomery_shenzhen()


if __name__ == "__main__":
    main()