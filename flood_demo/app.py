"""Client demo app for the flood detection prototype.

Run first:  .venv\\Scripts\\python flood_demo\\run_event.py   (precomputes the USGS event)
Then:       .venv\\Scripts\\python flood_demo\\app.py         (opens http://127.0.0.1:7860)
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import pipeline as P

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
LOCAL_TZ = ZoneInfo("America/Chicago")

# --- Recorded event (precomputed by run_event.py) -----------------------------

ROWS = []
if (OUT / "results.csv").exists():
    with open(OUT / "results.csv", encoding="utf-8") as f:
        ROWS = list(csv.DictReader(f))

TIMES = [datetime.fromisoformat(r["time_local"]) if r["time_local"] else None for r in ROWS]
COVS = [float(r["coverage_percent"]) if r["coverage_percent"] else np.nan for r in ROWS]


def event_chart(index: int):
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=100)
    t = [x for x, c in zip(TIMES, COVS) if x and not np.isnan(c)]
    c = [c for x, c in zip(TIMES, COVS) if x and not np.isnan(c)]
    flood = [r["status"] == "FLOOD" for r, x, cc in zip(ROWS, TIMES, COVS) if x and not np.isnan(cc)]
    for k in range(len(t) - 1):
        if flood[k]:
            ax.axvspan(t[k], t[k + 1], color="#d62728", alpha=0.15, lw=0)
    ax.plot(t, c, color="#1f5fbf", lw=1.6, label="Water in dry zone (%)")
    ax.axhline(P.THRESHOLD_PERCENT, color="#444", ls="--", lw=1, label=f"Threshold {P.THRESHOLD_PERCENT:.0f}%")
    if TIMES and TIMES[index]:
        ax.axvline(TIMES[index], color="black", lw=1.5)
    ax.set_ylim(-2, 102)
    ax.set_ylabel("% of dry zone")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=LOCAL_TZ))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def show_frame(index: int):
    index = int(index)
    r = ROWS[index]
    img = str(OUT / "frames" / r["frame_file"])
    when = TIMES[index].strftime("%A %d %B %Y, %H:%M CDT") if TIMES[index] else r["source_file"]
    cov = r["coverage_percent"] or "n/a"
    status = r["status"]
    icon = "🚨" if status == "FLOOD" else ("🌙" if status.startswith("SKIPPED") else "✅")
    info = f"### {icon} {status}\n**{when}**  \nWater in dry zone: **{cov}%**  (flood rule: above {P.THRESHOLD_PERCENT:.0f}% for {P.CONSECUTIVE_FRAMES} frames in a row)"
    return img, info, event_chart(index)


def step(index: int):
    return (int(index) + 1) % len(ROWS)


# --- Live model for uploads (loaded on first use) -----------------------------

_SEG = None


def segmenter():
    global _SEG
    if _SEG is None:
        _SEG = P.WaterSegmenter()
    return _SEG


def analyse_image(image, zone_top):
    if image is None:
        return None, "Upload an image first."
    image = P.prepare(Image.fromarray(image) if isinstance(image, np.ndarray) else image)
    polygon = P.bottom_zone(zone_top / 100.0)
    water = segmenter().water_mask(image)
    cov = P.coverage_percent(water, P.dry_zone_mask(image.height, image.width, polygon))
    above = cov > P.THRESHOLD_PERCENT
    status = "WATER IN DRY ZONE" if above else "DRY ZONE CLEAR"
    overlay = P.draw_overlay(image, water, polygon, cov, status)
    note = (
        f"### {'⚠️' if above else '✅'} {cov:.1f}% of the dry zone is water\n"
        f"A single image is above the {P.THRESHOLD_PERCENT:.0f}% threshold: **{'yes' if above else 'no'}**. "
        f"A flood is reported only after {P.CONSECUTIVE_FRAMES} frames in a row are above it (see the video tab)."
    )
    return overlay, note


def analyse_video(video_path, every_seconds, zone_top, progress=gr.Progress()):
    if not video_path:
        return [], "Upload a video first.", None
    frames = P.extract_video_frames(video_path, every_seconds=float(every_seconds), max_frames=60)
    if not frames:
        return [], "Could not read any frames from this video.", None
    polygon = P.bottom_zone(zone_top / 100.0)
    rule = P.FloodRule()
    gallery, secs, covs, flags = [], [], [], []
    zone = None
    for t, img in progress.tqdm(frames, desc="Analysing frames"):
        img = P.prepare(img)
        if zone is None or zone.shape != (img.height, img.width):
            zone = P.dry_zone_mask(img.height, img.width, polygon)
        water = segmenter().water_mask(img)
        cov = P.coverage_percent(water, zone)
        flood = rule.update(cov)
        status = "FLOOD" if flood else "NORMAL"
        gallery.append((P.draw_overlay(img, water, polygon, cov, status, f"t = {t:.1f} s"), f"{t:.1f}s  {cov:.0f}%  {status}"))
        secs.append(t), covs.append(cov), flags.append(flood)

    fig, ax = plt.subplots(figsize=(10, 3), dpi=100)
    for k in range(len(secs) - 1):
        if flags[k]:
            ax.axvspan(secs[k], secs[k + 1], color="#d62728", alpha=0.15, lw=0)
    ax.plot(secs, covs, color="#1f5fbf", marker="o", ms=3)
    ax.axhline(P.THRESHOLD_PERCENT, color="#444", ls="--", lw=1)
    ax.set_ylim(-2, 102), ax.set_xlabel("seconds"), ax.set_ylabel("% of dry zone"), ax.grid(alpha=0.25)
    fig.tight_layout()

    if any(flags):
        first = secs[flags.index(True)]
        summary = f"### 🚨 FLOOD detected, first reported at {first:.1f} s\n{sum(flags)} of {len(flags)} frames reported as flood."
    else:
        summary = f"### ✅ No flood detected\nMax water in dry zone: {max(covs):.1f}% across {len(covs)} frames."
    return gallery, summary, fig


# --- Layout --------------------------------------------------------------------

INTRO = f"""
# 🌊 Flood Detection: Prototype
Detects visible flooding in camera images. **Prototype**: it uses a general pretrained model
(`{P.MODEL_ID}`) with **no flood-specific training yet**.

**How it works:** 1. take a frame → 2. the model marks **water in blue** → 3. a fixed **dry zone** (yellow outline)
covers ground that should be dry → 4. measure **% of the dry zone that is water** → 5. report **FLOOD** when it stays above
**{P.THRESHOLD_PERCENT:.0f}% for {P.CONSECUTIVE_FRAMES} frames in a row**.
"""

with gr.Blocks(title="Flood Detection Prototype") as demo:
    gr.Markdown(INTRO)

    with gr.Tab("Recorded flood event (USGS, June 2024)"):
        if not ROWS:
            gr.Markdown("⚠️ No precomputed results. Run `flood_demo/run_event.py` first.")
        else:
            gr.Markdown(
                "USGS river camera, **Big Sioux River at Akron, Iowa**, 18–30 June 2024, about one image per hour. "
                "Dry zone = the grass bank in front of the camera. Drag the slider or press **Play**."
            )
            with gr.Row():
                play = gr.Button("▶ Play", variant="primary", scale=0)
                pause = gr.Button("⏸ Pause", scale=0)
                slider = gr.Slider(0, len(ROWS) - 1, value=0, step=1, label="Frame", scale=4)
            with gr.Row():
                frame_img = gr.Image(label="Camera frame", type="filepath", height=480, scale=3)
                frame_info = gr.Markdown()
            chart = gr.Plot(label="Water in dry zone over time")
            timer = gr.Timer(0.6, active=False)

            slider.change(show_frame, slider, [frame_img, frame_info, chart], show_progress="hidden")
            timer.tick(step, slider, slider, show_progress="hidden")
            play.click(lambda: gr.Timer(active=True), None, timer)
            pause.click(lambda: gr.Timer(active=False), None, timer)
            demo.load(show_frame, slider, [frame_img, frame_info, chart])

    with gr.Tab("Try an image"):
        gr.Markdown("Upload any photo. The dry zone is the bottom part of the image: set where it starts.")
        with gr.Row():
            with gr.Column():
                in_img = gr.Image(label="Image", type="pil")
                zone_top_img = gr.Slider(10, 95, value=65, step=1, label="Dry zone starts at (% from top)")
                btn_img = gr.Button("Detect water", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Result")
                out_note = gr.Markdown()
        btn_img.click(analyse_image, [in_img, zone_top_img], [out_img, out_note])

    with gr.Tab("Try a video"):
        gr.Markdown("Upload a recorded clip from a fixed camera. Up to 60 frames are analysed.")
        with gr.Row():
            in_vid = gr.Video(label="Video")
            with gr.Column():
                every = gr.Slider(0.5, 30, value=2, step=0.5, label="Seconds between frames")
                zone_top_vid = gr.Slider(10, 95, value=65, step=1, label="Dry zone starts at (% from top)")
                btn_vid = gr.Button("Analyse video", variant="primary")
                vid_summary = gr.Markdown()
        vid_chart = gr.Plot(label="Water in dry zone over time")
        vid_gallery = gr.Gallery(label="Frames", columns=4, height=420)
        btn_vid.click(analyse_video, [in_vid, every, zone_top_vid], [vid_gallery, vid_summary, vid_chart])

if __name__ == "__main__":
    demo.launch()
