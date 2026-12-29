"""Run the pipeline over the recorded USGS flood event and save the results.

Usage (from d:\\flood_project):
    .venv\\Scripts\\python flood_demo\\run_event.py

Writes to outputs/:
    results.csv          one row per frame: time, coverage %, status
    frames/*.jpg         each frame with water in blue, dry zone, status bar
    coverage_chart.png   coverage over time with the threshold and flood periods
    flood_demo.mp4       all frames as a video, for the backup demo
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import pipeline as P

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "usgs_IA_Big_Sioux_River_at_Akron_2024-06"
DEFAULT_OUTPUT = ROOT / "outputs"
LOCAL_TZ = ZoneInfo("America/Chicago")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DEFAULT_INPUT))
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--limit", type=int, default=0, help="process only the first N frames (for a quick test)")
    args = ap.parse_args()
    rows = run(args.input, args.output, limit=args.limit)
    summarize(rows)


def run(input_dir=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT, polygon=None, seg=None, limit=0, progress=None):
    """Run all 5 steps over a folder of images and write the results.

    polygon:  dry zone to use (default: the saved zone, see pipeline.load_dry_zone)
    seg:      an already loaded WaterSegmenter, to avoid loading the model twice
    progress: optional callback(done, total)
    """
    out = Path(output_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    polygon = polygon or P.load_dry_zone()

    frames = P.list_image_frames(input_dir)
    if limit:
        frames = frames[:limit]
    print(f"{len(frames)} frames from {input_dir}")
    print("Dry zone:", polygon)

    seg = seg or P.WaterSegmenter()
    print("Water classes used:", seg.water_labels)

    rule = P.FloodRule()
    rows = []
    t0 = time.time()
    zone = None
    for i, (ts, path) in enumerate(frames):
        if progress:
            progress(i, len(frames))
        image = P.prepare(Image.open(path))
        local = ts.astimezone(LOCAL_TZ) if ts else None
        when = local.strftime("%a %d %b %Y  %H:%M CDT") if local else path.name
        if zone is None or zone.shape != (image.height, image.width):
            zone = P.dry_zone_mask(image.height, image.width, polygon)

        light = P.brightness(image)
        if light < P.MIN_BRIGHTNESS:
            # Night frame: skipped, and the rule's counter is left as it was.
            water = np.zeros((image.height, image.width), bool)
            cov, status = float("nan"), "SKIPPED (dark)"
        else:
            water = seg.water_mask(image)
            cov = P.coverage_percent(water, zone)
            status = "FLOOD" if rule.update(cov) else "NORMAL"

        frame_name = f"{i:04d}.jpg"
        P.draw_overlay(image, water, polygon, 0.0 if np.isnan(cov) else cov, status, when).save(
            out / "frames" / frame_name, quality=88
        )
        rows.append(
            {
                "index": i,
                "time_utc": ts.isoformat() if ts else "",
                "time_local": local.isoformat() if local else "",
                "source_file": path.name,
                "frame_file": frame_name,
                "brightness": round(light, 1),
                "coverage_percent": "" if np.isnan(cov) else round(cov, 2),
                "status": status,
            }
        )
        done = i + 1
        eta = (time.time() - t0) / done * (len(frames) - done)
        print(f"[{done}/{len(frames)}] {when}  cov={cov:6.1f}%  {status:15s}  eta {eta/60:4.1f} min", flush=True)

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    make_chart(rows, out / "coverage_chart.png")
    make_video(out / "frames", out / "flood_demo.mp4")
    return rows


def make_chart(rows, path: Path) -> None:
    pts = [(r["time_local"], r["coverage_percent"], r["status"]) for r in rows if r["coverage_percent"] != ""]
    if not pts or not pts[0][0]:
        return
    from datetime import datetime

    t = [datetime.fromisoformat(p[0]) for p in pts]
    c = [p[1] for p in pts]
    flood = [p[2] == "FLOOD" for p in pts]

    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=110)
    for k in range(len(t) - 1):
        if flood[k]:
            ax.axvspan(t[k], t[k + 1], color="#d62728", alpha=0.15, lw=0)
    ax.plot(t, c, color="#1f5fbf", lw=1.8, marker="o", ms=2.5, label="Water in dry zone (%)")
    ax.axhline(P.THRESHOLD_PERCENT, color="#444", ls="--", lw=1, label=f"Threshold {P.THRESHOLD_PERCENT:.0f}%")
    ax.set_ylim(-2, 102)
    ax.set_ylabel("% of dry zone")
    ax.set_title("Big Sioux River at Akron, IA (USGS camera), June 2024. Red = FLOOD reported")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=LOCAL_TZ))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_video(frames_dir: Path, path: Path, fps: int = 4) -> None:
    files = sorted(frames_dir.glob("*.jpg"))
    if not files:
        return
    first = cv2.imread(str(files[0]))
    h, w = first.shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in files:
        img = cv2.imread(str(f))
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        vw.write(img)
    vw.release()


def summarize(rows) -> None:
    first_flood = next((r for r in rows if r["status"] == "FLOOD"), None)
    last_flood = next((r for r in reversed(rows) if r["status"] == "FLOOD"), None)
    n = {s: sum(r["status"].startswith(s) for r in rows) for s in ("NORMAL", "FLOOD", "SKIPPED")}
    print("\nSummary:", n)
    if first_flood:
        print("First FLOOD:", first_flood["time_local"], "| last FLOOD:", last_flood["time_local"])


if __name__ == "__main__":
    main()
