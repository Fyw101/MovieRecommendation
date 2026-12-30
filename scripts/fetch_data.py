"""下载并解压 MovieLens 数据集（均免 API key）。

    python scripts/fetch_data.py                      # ml-latest-small，约 1 MB（主数据集）
    python scripts/fetch_data.py --dataset ml-1m      # 约 6 MB，人群先验需要（age/gender/occupation）
    python scripts/fetch_data.py --all                # 两个都下
"""

from __future__ import annotations

import argparse
import ssl
import sys
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

DATASETS = {
    "ml-latest-small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
    "ml-1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
}
ROOT = Path(__file__).resolve().parents[1]


def _context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def fetch(name: str, dest: Path) -> bool:
    """返回是否真的下载了（已存在则跳过）。"""
    out_dir = dest / name
    marker = ".dat" if name == "ml-1m" else ".csv"
    probe = out_dir / (f"ratings{marker}")
    if probe.exists():
        print(f"已存在，跳过: {out_dir}")
        return False

    dest.mkdir(parents=True, exist_ok=True)
    url = DATASETS[name]
    print(f"下载 {url}")
    with urllib.request.urlopen(url, context=_context(), timeout=300) as resp:
        blob = resp.read()
    print(f"共 {len(blob) / 1024:.0f} KB，解压到 {dest}")
    with zipfile.ZipFile(BytesIO(blob)) as zf:
        members = [n for n in zf.namelist() if n.endswith(marker) or n.endswith("README.txt")]
        zf.extractall(dest, members=members)
    for path in sorted(out_dir.glob(f"*{marker}")):
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            rows = sum(1 for _ in fh) - 1
        print(f"  {path.name}: {rows} 行")
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="ml-latest-small")
    parser.add_argument("--all", action="store_true", help="下载全部数据集")
    args = parser.parse_args(argv)

    names = sorted(DATASETS) if args.all else [args.dataset]
    for name in names:
        fetch(name, args.dest)
    if "ml-1m" not in names and not (args.dest / "ml-1m" / "users.dat").exists():
        print("提示: 缺少 ml-1m，人群属性先验将不可用（--dataset ml-1m 或 --all 补下载）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
