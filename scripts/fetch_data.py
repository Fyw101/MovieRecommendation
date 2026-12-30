"""下载并解压 MovieLens ml-latest-small（约 1 MB，无需 API key）。

    python scripts/fetch_data.py [--dest data/raw]
"""

from __future__ import annotations

import argparse
import ssl
import sys
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
ROOT = Path(__file__).resolve().parents[1]


def _context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args(argv)

    out_dir = args.dest / "ml-latest-small"
    if (out_dir / "ratings.csv").exists():
        print(f"已存在，跳过: {out_dir}")
        return 0
    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"下载 {URL}")
    with urllib.request.urlopen(URL, context=_context(), timeout=120) as resp:
        blob = resp.read()
    print(f"共 {len(blob) / 1024:.0f} KB，解压到 {args.dest}")
    with zipfile.ZipFile(BytesIO(blob)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        zf.extractall(args.dest, members=names + ["ml-latest-small/README.txt"])
    for name in sorted((out_dir).glob("*.csv")):
        with name.open("r", encoding="utf-8") as fh:
            rows = sum(1 for _ in fh) - 1
        print(f"  {name.name}: {rows} 行")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
