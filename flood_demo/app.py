"""Client demo app for the flood detection prototype.

Run first:  .venv\\Scripts\\python flood_demo\\run_event.py   (precomputes the USGS event)
Then:       .venv\\Scripts\\python flood_demo\\app.py         (opens http://127.0.0.1:7860)
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import pipeline as P
import run_event

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
DATA = ROOT / "data" / "usgs_IA_Big_Sioux_River_at_Akron_2024-06"
LOCAL_TZ = ZoneInfo("America/Chicago")

# --- Recorded event (precomputed by run_event.py) -----------------------------

ROWS: list[dict] = []
TIMES: list = []
COVS: list[float] = []


def load_results() -> None:
    global ROWS, TIMES, COVS
    ROWS = []
    if (OUT / "results.csv").exists():
        with open(OUT / "results.csv", encoding="utf-8") as f:
            ROWS = list(csv.DictReader(f))
    TIMES = [datetime.fromisoformat(r["time_local"]) if r["time_local"] else None for r in ROWS]
    COVS = [float(r["coverage_percent"]) if r["coverage_percent"] else np.nan for r in ROWS]


load_results()


def event_chart(index: int):
    fig, ax = plt.subplots(figsize=(11, 3.0), dpi=100)
    keep = [k for k, (x, c) in enumerate(zip(TIMES, COVS)) if x and not np.isnan(c)]
    t = [TIMES[k] for k in keep]
    c = [COVS[k] for k in keep]
    flood = [ROWS[k]["status"] == "FLOOD" for k in keep]
    for k in range(len(t) - 1):
        if flood[k]:
            ax.axvspan(t[k], t[k + 1], color="#d62728", alpha=0.15, lw=0)
    ax.plot(t, c, color="#1f5fbf", lw=1.6, label="Water in dry zone (%)")
    ax.axhline(P.THRESHOLD_PERCENT, color="#444", ls="--", lw=1, label=f"Threshold {P.THRESHOLD_PERCENT:.0f}%")
    if 0 <= index < len(TIMES) and TIMES[index]:
        ax.axvline(TIMES[index], color="black", lw=1.5)
    ax.set_ylim(-2, 102)
    ax.set_ylabel("% of dry zone")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=LOCAL_TZ))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def show_frame(index: int):
    if not ROWS:
        return None, "⚠️ No precomputed results. Run `flood_demo/run_event.py` first.", None
    index = min(int(index), len(ROWS) - 1)
    r = ROWS[index]
    img = Image.open(OUT / "frames" / r["frame_file"]).copy()
    when = TIMES[index].strftime("%A %d %B %Y, %H:%M CDT") if TIMES[index] else r["source_file"]
    cov = r["coverage_percent"] or "n/a"
    status = r["status"]
    icon = "🚨" if status == "FLOOD" else ("🌙" if status.startswith("SKIPPED") else "✅")
    info = (
        f"## {icon} {status} &nbsp;·&nbsp; {when} &nbsp;·&nbsp; water in dry zone: **{cov}%**\n"
        f"Flood rule: above {P.THRESHOLD_PERCENT:.0f}% for {P.CONSECUTIVE_FRAMES} frames in a row."
    )
    return img, info, event_chart(index)


def step(index: int):
    return (int(index) + 1) % max(1, len(ROWS))


# --- Live model for the drawing tab (loaded on first use) ---------------------

_SEG = None


def segmenter():
    global _SEG
    if _SEG is None:
        _SEG = P.WaterSegmenter()
    return _SEG


# --- Draw dry zone ------------------------------------------------------------

SAMPLES = {
    "Dry day: 22 Jun 13:00": "IA_Big_Sioux_River_at_Akron___2024-06-22T18-00-02Z.jpg",
    "Dry day: 18 Jun 13:00": "IA_Big_Sioux_River_at_Akron___2024-06-18T18-00-02Z.jpg",
    "Flood: 24 Jun 13:00": "IA_Big_Sioux_River_at_Akron___2024-06-24T18-00-02Z.jpg",
    "Going down: 26 Jun 13:00": "IA_Big_Sioux_River_at_Akron___2024-06-26T18-00-09Z.jpg",
}
SAMPLES = {k: v for k, v in SAMPLES.items() if (DATA / v).exists()}


def load_sample(name: str):
    if name not in SAMPLES:
        return None
    return P.prepare(Image.open(DATA / SAMPLES[name]))


def render_zone(base: Image.Image | None, points):
    """The picture with the clicked points, the lines between them and a light fill."""
    if base is None:
        return None
    rgb = np.asarray(base.convert("RGB")).copy()
    h, w = rgb.shape[:2]
    px = np.array([(round(x * (w - 1)), round(y * (h - 1))) for x, y in points], np.int32)
    if len(px) >= 3:
        fill = rgb.copy()
        cv2.fillPoly(fill, [px], P.ZONE_RGB)
        rgb = cv2.addWeighted(fill, 0.25, rgb, 0.75, 0)
        cv2.polylines(rgb, [px], True, P.ZONE_RGB, 3, cv2.LINE_AA)
    elif len(px) == 2:
        cv2.line(rgb, tuple(map(int, px[0])), tuple(map(int, px[1])), P.ZONE_RGB, 3, cv2.LINE_AA)
    for k, (x, y) in enumerate(px):
        cv2.circle(rgb, (int(x), int(y)), 8, (230, 30, 30), -1, cv2.LINE_AA)
        cv2.circle(rgb, (int(x), int(y)), 8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(rgb, str(k + 1), (int(x) + 10, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return Image.fromarray(rgb)


def zone_status(points) -> str:
    n = len(points)
    if n < 3:
        return f"**{n} point{'s' if n != 1 else ''}** clicked. Click at least 3 corners around the area that should stay dry."
    return f"**{n} points**: shape ready. Press **Save dry zone** to use it everywhere."


def on_base_change(name, points):
    base = load_sample(name)
    return base, render_zone(base, points), None


def on_upload(img, points):
    if img is None:
        return gr.skip(), gr.skip()
    base = P.prepare(img)
    return base, render_zone(base, points)


def on_click(base, points, evt: gr.SelectData):
    if base is None or evt.index is None:
        return points, render_zone(base, points), zone_status(points)
    x, y = evt.index[0], evt.index[1]
    points = points + [(min(max(x / (base.width - 1), 0.0), 1.0), min(max(y / (base.height - 1), 0.0), 1.0))]
    return points, render_zone(base, points), zone_status(points)


def on_undo(base, points):
    points = points[:-1]
    return points, render_zone(base, points), zone_status(points)


def on_clear(base):
    return [], render_zone(base, []), zone_status([])


def on_load_saved(base):
    points = P.load_dry_zone()
    return points, render_zone(base, points), "Loaded the saved dry zone. " + zone_status(points)


def on_save(points):
    if len(points) < 3:
        return "⚠️ Click at least 3 corners before saving."
    P.save_dry_zone(points, note="Drawn in the app")
    return (
        f"✅ Saved {len(points)} points to `dry_zone.json`. "
        "Press **Re-run flood event** to update the recorded event with it."
    )


def on_check(base, points):
    if base is None:
        return None, "Pick a picture first."
    if len(points) < 3:
        return None, "⚠️ Click at least 3 corners first."
    water = segmenter().water_mask(base)
    cov = P.coverage_percent(water, P.dry_zone_mask(base.height, base.width, points))
    status = "WATER IN DRY ZONE" if cov > P.THRESHOLD_PERCENT else "DRY ZONE CLEAR"
    return P.draw_overlay(base, water, points, cov, status), f"### {cov:.1f}% of your zone is water on this picture"


def on_rerun(progress=gr.Progress()):
    polygon = P.load_dry_zone()
    progress(0, desc="Loading model")
    rows = run_event.run(
        DATA,
        OUT,
        polygon=polygon,
        seg=segmenter(),
        progress=lambda done, total: progress((done, total), desc="Processing pictures"),
    )
    load_results()
    flood = [r for r in rows if r["status"] == "FLOOD"]
    msg = f"✅ Re-ran {len(rows)} pictures with the saved dry zone. {len(flood)} reported as FLOOD"
    if flood:
        msg += f", from {flood[0]['time_local'][:16].replace('T', ' ')} to {flood[-1]['time_local'][:16].replace('T', ' ')} CDT"
    return msg + ". Open the first tab to see the new results."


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
        gr.Markdown(
            "USGS river camera, **Big Sioux River at Akron, Iowa**, 17–30 June 2024, about one image per hour. "
            "Dry zone = the grass bank in front of the camera. Drag the slider or press **Play**."
        )
        with gr.Row():
            play = gr.Button("▶ Play", variant="primary", scale=0)
            pause = gr.Button("⏸ Pause", scale=0)
            slider = gr.Slider(0, max(0, len(ROWS) - 1), value=0, step=1, label="Frame", scale=4)
        frame_info = gr.Markdown()
        frame_img = gr.Image(label="Camera frame", type="pil", height=520)
        chart = gr.Plot(label="Water in dry zone over time")
        timer = gr.Timer(0.6, active=False)

        slider.change(show_frame, slider, [frame_img, frame_info, chart], show_progress="hidden")
        timer.tick(step, slider, slider, show_progress="hidden")
        play.click(lambda: gr.Timer(active=True), None, timer)
        pause.click(lambda: gr.Timer(active=False), None, timer)
        demo.load(show_frame, slider, [frame_img, frame_info, chart])

    with gr.Tab("Draw dry zone"):
        gr.Markdown(
            "Draw the area that should **normally be dry** (a road, walkway or bank). "
            "**Click the corners on the picture** one by one; the shape closes by itself. "
            "Draw it once per camera; the AI then checks for water inside it on every picture."
        )
        base_state = gr.State(load_sample(next(iter(SAMPLES))) if SAMPLES else None)
        points_state = gr.State(P.load_dry_zone())
        with gr.Row():
            with gr.Column(scale=3):
                draw_img = gr.Image(
                    value=render_zone(base_state.value, points_state.value),
                    label="Click the corners of the dry area",
                    type="pil",
                    interactive=False,
                    height=520,
                )
            with gr.Column(scale=1):
                sample_pick = gr.Dropdown(list(SAMPLES), value=next(iter(SAMPLES), None), label="Picture to draw on")
                upload = gr.Image(label="…or upload your own camera picture", type="pil", height=150)
                zone_msg = gr.Markdown(zone_status(points_state.value))
                with gr.Row():
                    undo_btn = gr.Button("↶ Undo last point")
                    clear_btn = gr.Button("✖ Clear")
                load_btn = gr.Button("Load saved zone")
                save_btn = gr.Button("💾 Save dry zone", variant="primary")
                check_btn = gr.Button("🔍 Check water on this picture")
                rerun_btn = gr.Button("🔁 Re-run flood event with saved zone")
                save_msg = gr.Markdown()
        check_img = gr.Image(label="Water check with your zone", type="pil", height=420)

        sample_pick.change(on_base_change, [sample_pick, points_state], [base_state, draw_img, check_img])
        upload.change(on_upload, [upload, points_state], [base_state, draw_img])
        draw_img.select(on_click, [base_state, points_state], [points_state, draw_img, zone_msg])
        undo_btn.click(on_undo, [base_state, points_state], [points_state, draw_img, zone_msg])
        clear_btn.click(on_clear, base_state, [points_state, draw_img, zone_msg])
        load_btn.click(on_load_saved, base_state, [points_state, draw_img, zone_msg])
        save_btn.click(on_save, points_state, save_msg)
        check_btn.click(on_check, [base_state, points_state], [check_img, save_msg])
        rerun_btn.click(on_rerun, None, save_msg).then(show_frame, slider, [frame_img, frame_info, chart])

if __name__ == "__main__":
    demo.launch()
