"""Flood detection prototype: the 5-step pipeline from the engineering brief.

1. Extract frames      -> list_image_frames() / extract_video_frames()
2. Segment water       -> WaterSegmenter (pretrained ADE20K model, NOT fine-tuned)
3. Define the dry zone -> DRY_ZONE polygon + dry_zone_mask()
4. Measure coverage    -> coverage_percent()
5. Apply the flood rule-> FloodRule (threshold % over N consecutive frames)

Prototype for a client demo. Step 2 uses a general pretrained model that already
knows "water", "river", "sea" and "lake", so no training is needed. The real POC
would replace it with a model fine-tuned on the client's camera.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

# --- Settings ---------------------------------------------------------------

# Pretrained semantic segmentation model, trained on ADE20K (150 classes,
# including water). Released by Meta. The code is MIT, but the Hugging Face model
# card lists the weights as "license: other": confirm before commercial use.
MODEL_ID = "facebook/mask2former-swin-tiny-ade-semantic"

# ADE20K class names that count as water.
WATER_CLASS_NAMES = {"water", "sea", "river", "lake", "waterfall"}

# Default dry zone for the USGS Big Sioux River at Akron camera: the grass bank
# in the foreground. Points are (x, y) as fractions of image width and height.
# A zone drawn in the app's "Draw dry zone" tab is saved to ZONE_FILE and used
# instead (see load_dry_zone).
DRY_ZONE = [(0.0, 0.66), (1.0, 0.64), (1.0, 1.0), (0.0, 1.0)]
ZONE_FILE = Path(__file__).resolve().parent.parent / "dry_zone.json"

# Flood rule starting values from the brief (untested, tune on validation data).
THRESHOLD_PERCENT = 10.0
CONSECUTIVE_FRAMES = 3

# Images are shrunk to this width before segmentation, which keeps CPU time low.
WORK_WIDTH = 960

# Frames darker than this mean grey level (0-255) are treated as night and skipped.
MIN_BRIGHTNESS = 45


# --- Step 1: extract frames -------------------------------------------------

_TS = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})Z")


def timestamp_from_name(name: str) -> datetime | None:
    """USGS filenames end in e.g. ___2024-06-23T18-00-12Z.jpg (UTC)."""
    m = _TS.search(name)
    if not m:
        return None
    return datetime.strptime("{}T{}:{}:{}".format(*m.groups()), "%Y-%m-%dT%H:%M:%S").replace(
        tzinfo=timezone.utc
    )


def list_image_frames(folder: str | Path) -> list[tuple[datetime | None, Path]]:
    """Image files in a folder, sorted by the timestamp in their names."""
    files = [p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    frames = [(timestamp_from_name(p.name), p) for p in files]
    return sorted(frames, key=lambda f: (f[0] is None, f[0] or datetime.min.replace(tzinfo=timezone.utc), f[1].name))


def extract_video_frames(video_path: str | Path, every_seconds: float = 1.0, max_frames: int = 120):
    """Take one frame every `every_seconds` from a recorded video.

    Returns a list of (seconds_from_start, PIL image).
    """
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * every_seconds)))
    frames, index = [], 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            frames.append((index / fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
        index += 1
    cap.release()
    return frames


def prepare(image: Image.Image) -> Image.Image:
    """RGB and resized to WORK_WIDTH, keeping the aspect ratio."""
    image = image.convert("RGB")
    if image.width > WORK_WIDTH:
        h = round(image.height * WORK_WIDTH / image.width)
        image = image.resize((WORK_WIDTH, h), Image.BILINEAR)
    return image


def brightness(image: Image.Image) -> float:
    return float(np.asarray(image.convert("L")).mean())


# --- Step 2: segment water --------------------------------------------------


class WaterSegmenter:
    """Marks water pixels with a pretrained ADE20K segmentation model."""

    def __init__(self, model_id: str = MODEL_ID):
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_id).eval()
        id2label = self.model.config.id2label
        self.water_ids = sorted(
            int(i)
            for i, name in id2label.items()
            if {part.strip() for part in name.lower().split(",")} & WATER_CLASS_NAMES
        )
        self.water_labels = [id2label[i] for i in self.water_ids]
        if not self.water_ids:
            raise RuntimeError(f"No water classes found in {model_id}")

    @torch.inference_mode()
    def water_mask(self, image: Image.Image) -> np.ndarray:
        """Boolean array (H, W): True where the model sees water."""
        inputs = self.processor(images=image, return_tensors="pt")
        outputs = self.model(**inputs)
        seg = self.processor.post_process_semantic_segmentation(
            outputs, target_sizes=[(image.height, image.width)]
        )[0]
        return np.isin(seg.cpu().numpy(), self.water_ids)


# --- Step 3: define the dry zone ---------------------------------------------


def dry_zone_mask(height: int, width: int, polygon=DRY_ZONE) -> np.ndarray:
    pts = np.array([(round(x * (width - 1)), round(y * (height - 1))) for x, y in polygon], np.int32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def load_dry_zone() -> list[tuple[float, float]]:
    """The hand-drawn zone from ZONE_FILE, or the default DRY_ZONE if none is saved."""
    try:
        data = json.loads(ZONE_FILE.read_text(encoding="utf-8"))
        polygon = [(float(x), float(y)) for x, y in data["polygon"]]
        if len(polygon) >= 3:
            return polygon
    except (FileNotFoundError, KeyError, ValueError, TypeError):
        pass
    return list(DRY_ZONE)


def save_dry_zone(polygon, note: str = "") -> None:
    if len(polygon) < 3:
        raise ValueError("A dry zone needs at least 3 points")
    data = {"polygon": [[round(x, 4), round(y, 4)] for x, y in polygon], "note": note}
    ZONE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def bottom_zone(top: float) -> list[tuple[float, float]]:
    """A simple dry zone: everything below `top` (fraction of height)."""
    return [(0.0, top), (1.0, top), (1.0, 1.0), (0.0, 1.0)]


# --- Step 4: measure coverage ------------------------------------------------


def coverage_percent(water: np.ndarray, zone: np.ndarray) -> float:
    return float(water[zone].mean() * 100.0) if zone.any() else 0.0


# --- Step 5: apply the flood rule --------------------------------------------


@dataclass
class FloodRule:
    threshold: float = THRESHOLD_PERCENT
    consecutive: int = CONSECUTIVE_FRAMES
    count: int = 0

    def update(self, coverage: float) -> bool:
        """Feed one frame's coverage. Returns True while a flood is reported."""
        self.count = self.count + 1 if coverage > self.threshold else 0
        return self.count >= self.consecutive


# --- Drawing -----------------------------------------------------------------

WATER_RGB = (30, 120, 255)
ZONE_RGB = (255, 215, 0)


def draw_overlay(
    image: Image.Image,
    water: np.ndarray,
    polygon,
    coverage: float,
    status: str,
    caption: str = "",
) -> Image.Image:
    """Image with water in blue, the dry zone outlined, and a status banner."""
    rgb = np.asarray(image.convert("RGB")).copy()
    tint = np.array(WATER_RGB, np.float32)
    rgb[water] = (rgb[water] * 0.45 + tint * 0.55).astype(np.uint8)

    h, w = rgb.shape[:2]
    pts = np.array([(round(x * (w - 1)), round(y * (h - 1))) for x, y in polygon], np.int32)
    cv2.polylines(rgb, [pts], True, ZONE_RGB, 3, cv2.LINE_AA)

    flood = status.startswith("FLOOD")
    bar_h = 54
    bar_color = (200, 30, 30) if flood else (40, 140, 60)
    if status.startswith("SKIPPED"):
        bar_color = (90, 90, 90)
    cv2.rectangle(rgb, (0, h - bar_h), (w, h), bar_color, -1)
    left = f"Water in dry zone: {coverage:5.1f}%"
    cv2.putText(rgb, left, (14, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.95, 2)
    cv2.putText(rgb, status, (w - tw - 14, h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    if caption:
        cv2.rectangle(rgb, (0, 0), (w, 34), (0, 0, 0), -1)
        cv2.putText(rgb, caption, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return Image.fromarray(rgb)
