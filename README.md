# Flood detection prototype

Detects visible flooding in images from a fixed camera. This is an early prototype: it uses a
general pretrained segmentation model that already recognises water
(`facebook/mask2former-swin-tiny-ade-semantic`, trained on ADE20K). Nothing is fine-tuned yet.

**Licence:** the Mask2Former code is MIT, but the Hugging Face model card lists these weights as
`license: other` with no terms given. Confirm the weights may be used commercially before any client use.

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. Extract frames | Read images (sorted by timestamp) or sample frames from a video | `pipeline.list_image_frames`, `pipeline.extract_video_frames` |
| 2. Segment water | The model labels every pixel; the classes water, sea, river, lake and waterfall count as water | `pipeline.WaterSegmenter` |
| 3. Define the dry zone | A fixed polygon over ground that should normally be dry | `pipeline.DRY_ZONE` |
| 4. Measure coverage | % of the dry zone that the model marks as water | `pipeline.coverage_percent` |
| 5. Apply the flood rule | FLOOD when coverage is above 10% for 3 frames in a row | `pipeline.FloodRule` |

The threshold (10%) and frame count (3) are untested starting values. Tune them on validation footage,
never on the test set.

## Setup

Python 3.12 or newer. CPU only, no GPU needed.

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The model (about 200 MB) downloads from Hugging Face on first run.

## Run

The dataset and the precomputed results are included in the repo, so the app works right away:

```
python flood_demo/app.py             # demo app at http://127.0.0.1:7860
```

To rerun the pipeline yourself, for example after changing a setting in `pipeline.py`:

```
python flood_demo/run_event.py       # about 4 minutes on CPU, overwrites outputs/
```

## What's in the repo

| Path | Contents |
|---|---|
| `data/usgs_IA_Big_Sioux_River_at_Akron_2024-06/` | 195 USGS camera images of the June 2024 flood (about 55 MB) |
| `data/akron_contact_sheet.jpg` | One image per day, to see the whole event at a glance |
| `outputs/results.csv` | One row per image: time, % water in the dry zone, NORMAL or FLOOD |
| `outputs/frames/` | Each image with the water in blue, the dry zone in yellow and the status |
| `outputs/coverage_chart.png` | Coverage over time, with the flood periods in red |
| `outputs/flood_demo.mp4` | All frames as a video, a backup for the live demo |

`python flood_demo/download_data.py` downloads the images again from USGS, or other dates and
cameras with `--cam`, `--after` and `--before`.

The app has two tabs:

- **Recorded flood event**: steps through the precomputed USGS flood with a Play button and a coverage chart.
- **Draw dry zone**: click the corners of the area that should stay dry, on a sample frame or an uploaded
  picture. **Save** writes it to `dry_zone.json`; **Check** shows the water inside it on the current picture;
  **Re-run** processes the recorded event again with the new zone (about 4 minutes).

Without a `dry_zone.json`, the default zone in `pipeline.DRY_ZONE` (the Akron grass bank) is used.

## Demo data

USGS camera `IA_Big_Sioux_River_at_Akron` (site 06485500), 18–30 June 2024. The grass bank in
front of the camera is dry until 22 June, goes under water that afternoon and dries out from 27 June.
Source and licence details are in [data/SOURCES.md](data/SOURCES.md).

On this event the prototype reports FLOOD from 22 June 17:00 to 27 June 17:00 CDT, with no
false alarms on the dry days before.

## Known limits

- Not trained on flood images. Muddy water, night, glare and rain may be missed or misread.
- Wet, flattened grass in evening light is sometimes marked as water.
- Tested on one river camera only. Results do not show how it performs on street cameras.
- The dry zone is set by hand for this camera and must be redrawn for any other camera.
