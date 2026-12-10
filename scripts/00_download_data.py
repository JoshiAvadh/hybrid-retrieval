"""Download FiQA (BEIR version) and verify its MD5 checksum.

    python scripts/00_download_data.py                 # download from the BEIR mirror
    python scripts/00_download_data.py --zip fiqa.zip  # or use a copy you already have
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
from hybridrag import config as C
from hybridrag.data import download_fiqa

p = argparse.ArgumentParser()
p.add_argument("--zip", type=Path, default=None, help="path to an existing fiqa.zip")
args = p.parse_args()

C.ensure_dirs()
info = download_fiqa(args.zip)
C.save_json(info, C.TABLES / "download_info.json")
print(info)
