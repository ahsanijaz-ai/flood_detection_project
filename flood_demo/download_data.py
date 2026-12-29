"""Download the demo images from the USGS NIMS camera API (no API key needed).

Usage (from the project root):
    python flood_demo/download_data.py

Default: camera IA_Big_Sioux_River_at_Akron, 18-30 June 2024 (195 images, about 55 MB).
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.waterdata.usgs.gov/nims/v0"
ROOT = Path(__file__).resolve().parent.parent


def get_json(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="IA_Big_Sioux_River_at_Akron")
    ap.add_argument("--after", default="2024-06-18T00:00:00.000")
    ap.add_argument("--before", default="2024-07-01T00:00:00.000")
    ap.add_argument("--out", default=None, help="output folder (default: data/usgs_<cam>_<yyyy-mm>)")
    args = ap.parse_args()

    cams = get_json(f"{API}/cameras?camId={urllib.parse.quote(args.cam)}")
    cam = cams[0] if isinstance(cams, list) else cams
    base = cam["overlayDir"]

    q = urllib.parse.urlencode({"camId": args.cam, "recent": "false", "after": args.after, "before": args.before})
    files = get_json(f"{API}/listFiles?{q}")
    out = Path(args.out) if args.out else ROOT / "data" / f"usgs_{args.cam}_{args.after[:7]}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} images -> {out}")

    def fetch(name: str) -> None:
        target = out / name
        if not target.exists():
            urllib.request.urlretrieve(base + name, target)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, files))
    print("done")


if __name__ == "__main__":
    main()
