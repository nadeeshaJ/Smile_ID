"""
AI Zen Tutor — Synthetic Worksheet Dataset Generator
=====================================================
Generates privacy-safe, fully synthetic maths worksheet images for academic
deep learning experimentation. Emotion cues are learner-selected stickers or
hand-drawn art only; support_level is rule-based, not a clinical diagnosis.

Usage:
    python dataset_generation.py --num_samples 12 --preview_only
    python dataset_generation.py --num_samples 2000 --seed 42

Optional dataset paths (download separately or use auto-fetch for OpenMoji):
    --math_symbols_dir  path to Handwritten Math Symbols folder
    --emotion_dir       path to emotion sticker images folder
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import string
import zipfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps
from sklearn.model_selection import train_test_split

from augmentations import (
    apply_capture_augmentations,
    apply_math_crop_augment,
    create_paper_background,
    pick_paper_style,
    tags_to_string,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CANVAS_W, CANVAS_H = 800, 1000
MATH_CROP_SIZE = 128
EMOTION_CROP_SIZE = 128
FOOTER_TOP = 780
TITLE = "AI Zen Tutor Practice"

SECTION_TITLES = [
    "Practice: Addition & Subtraction",
    "Practice: Multiplication Facts",
    "Practice: Division Facts",
    "Practice: Mixed Number Operations",
]

EMOTION_CLASSES = ["happy", "sad", "angry", "worried", "confused", "neutral"]

# Stage 1 training classes — worksheets use ONLY these symbol folders from Raw_data
STAGE1_MATH_CLASSES: Tuple[str, ...] = tuple("0123456789") + ("+", "-", "×", "÷", "=")

# Stage 2 emotion classes (OpenMoji learner-selected cues)
STAGE2_EMOTION_CLASSES: Tuple[str, ...] = tuple(EMOTION_CLASSES)

# Expanded OpenMoji hex codes (color/72x72) — aligned with Stage 2 classifier
OPENMOJI_EMOTIONS = {
    "happy": [
        "1F600", "1F601", "1F602", "1F603", "1F604", "1F605", "1F606", "1F607",
        "1F608", "1F609", "1F60A", "1F60B", "1F642", "1F917", "1F929", "1F970",
        "1F973", "1F978",
    ],
    "sad": [
        "1F614", "1F61E", "1F622", "1F623", "1F625", "1F626", "1F627", "1F629",
        "1F62D", "1F97A",
    ],
    "angry": ["1F620", "1F621", "1F624", "1F92C", "1F975", "1F976", "1F47F"],
    "worried": ["1F625", "1F628", "1F630", "1F631", "1F632", "1F635"],
    "confused": ["1F615", "1F616", "1F62F", "1F633", "1F928", "1F914", "1F644"],
    "neutral": ["1F610", "1F611", "1F636", "1F637", "1F643"],
}

MATH_CLASS_ALIASES = {
    "0": "0", "1": "1", "2": "2", "3": "3", "4": "4",
    "5": "5", "6": "6", "7": "7", "8": "8", "9": "9",
    "+": "+", "plus": "+", "add": "+",
    "-": "-", "minus": "-", "subtract": "-", "sub": "-",
    "times": "×", "x": "×", "*": "×", "multiply": "×", "mul": "×",
    "divide": "÷", "/": "÷", "div": "÷",
    "=": "=", "equals": "=", "eq": "=",
}

OPERATIONS = [
    ("+", lambda a, b: a + b),
    ("-", lambda a, b: a - b),
    ("×", lambda a, b: a * b),
    ("÷", lambda a, b: a // b if b else 0),
]

FEEDBACK_MESSAGES = {
    "praise": "Excellent work! Let's try the next one.",
    "gentle_hint": "Good try. Check the symbol carefully and try again.",
    "step_by_step_help": "No worries. Let's solve it step by step.",
    "pause_and_retry": "This looks tricky. Let's take a short pause and try an easier example.",
    "rewrite_clearly": "Your answer is a little unclear. Try writing it again slowly.",
}


@dataclass
class GenerationConfig:
    output_dir: Path = Path("AI_Zen_Worksheet_Dataset")
    math_symbols_dir: Optional[Path] = None
    emotion_dir: Optional[Path] = None
    num_samples: int = 500
    seed: int = 42
    preview_only: bool = False
    auto_fetch_openmoji: bool = True
    real_world_augment: bool = False
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15


@dataclass
class QuestionSpec:
    text: str
    correct_answer: int
    operation: str
    operands: Tuple[int, int]


@dataclass
class AnswerRender:
    """One handwritten/scribble mark on the worksheet."""
    question_idx: int
    render_box_idx: int
    content: str  # digits | scribble
    answer_value: Optional[int]
    placement: str  # in_box | outside_box
    is_target: bool


@dataclass
class SampleRecord:
    sample_id: str
    worksheet_image_path: str
    math_crop_path: str
    emotion_crop_path: str
    question_text: str
    correct_answer: int
    student_answer: int
    is_correct: bool
    math_label: str
    emotion_label: str
    emotion_mode: str
    section_title: str
    attempt_count: int
    has_crossout: bool
    has_eraser_marks: bool
    has_repeated_attempt: bool
    confidence_group: str
    support_level: str
    feedback_type: str
    feedback_message: str
    augmentation_tags: str
    num_questions_on_sheet: int
    num_questions_answered: int
    target_placement: str
    has_wrong_box_mistake: bool
    has_scribble_instead_of_answer: bool
    raw_data_math_dir: str
    raw_data_emotion_dir: str
    emotion_sticker_file: str
    target_symbol_files: str


# ---------------------------------------------------------------------------
# Font helpers
# ---------------------------------------------------------------------------

def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Dataset loading / fallbacks
# ---------------------------------------------------------------------------

def normalize_math_class(name: str) -> Optional[str]:
    key = name.strip().lower().replace(" ", "_")
    return MATH_CLASS_ALIASES.get(key, MATH_CLASS_ALIASES.get(name.strip()))


def discover_math_symbol_images(root: Path) -> Dict[str, List[Path]]:
    """Map Stage 1 symbol classes -> image paths (ignores dec/x/y/z unless aliased to Stage 1)."""
    mapping: Dict[str, List[Path]] = {c: [] for c in STAGE1_MATH_CLASSES}
    if not root or not root.exists():
        return mapping

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    for path in root.rglob("*"):
        if path.suffix.lower() not in exts:
            continue
        cls = normalize_math_class(path.parent.name)
        if cls and cls in mapping:
            mapping[cls].append(path)
    return mapping


def fetch_openmoji_subset(cache_dir: Path) -> Path:
    """Download a small subset of OpenMoji PNGs for emotion stickers."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://raw.githubusercontent.com/hfg-gmuend/openmoji/master/color/72x72"
    for emotion, codes in OPENMOJI_EMOTIONS.items():
        dest_folder = cache_dir / emotion
        dest_folder.mkdir(exist_ok=True)
        for code in codes:
            dest = dest_folder / f"{code}.png"
            if dest.exists():
                continue
            url = f"{base_url}/{code}.png"
            try:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                dest.write_bytes(resp.content)
            except requests.RequestException as exc:
                print(f"  [warn] Could not fetch {url}: {exc}")
    return cache_dir


def find_openmoji_png_root(base: Path) -> Optional[Path]:
    """Locate OpenMoji colour PNG folder (prefers 72x72 for worksheets)."""
    if not base or not base.exists():
        return None
    candidates = [
        base / "color" / "72x72",
        base / "72x72",
        base / "color" / "618x618",
        base,
    ]
    for folder in candidates:
        if folder.is_dir() and any(folder.glob("1F*.png")):
            return folder
    return None


def discover_emotion_images_from_hex(png_root: Path) -> Dict[str, List[Path]]:
    """Map emotion classes to OpenMoji PNGs by hex filename (e.g. 1F60A.png)."""
    mapping: Dict[str, List[Path]] = {e: [] for e in EMOTION_CLASSES}
    index = {p.stem.upper(): p for p in png_root.glob("*.png")}
    for emotion, codes in OPENMOJI_EMOTIONS.items():
        for code in codes:
            path = index.get(code.upper())
            if path:
                mapping[emotion].append(path)
    return mapping


def discover_emotion_images(root: Path) -> Dict[str, List[Path]]:
    mapping: Dict[str, List[Path]] = {e: [] for e in EMOTION_CLASSES}
    if not root or not root.exists():
        return mapping

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    for path in root.rglob("*"):
        if path.suffix.lower() not in exts:
            continue
        folder = path.parent.name.lower()
        for emotion in EMOTION_CLASSES:
            if emotion in folder or emotion in path.stem.lower():
                mapping[emotion].append(path)
                break

    png_root = find_openmoji_png_root(root)
    if png_root:
        for emotion, paths in discover_emotion_images_from_hex(png_root).items():
            mapping[emotion].extend(paths)

    for emotion in EMOTION_CLASSES:
        seen = set()
        unique: List[Path] = []
        for p in mapping[emotion]:
            key = str(p.resolve())
            if key not in seen:
                seen.add(key)
                unique.append(p)
        mapping[emotion] = unique
    return mapping


def _draw_handwritten_char(draw: ImageDraw.ImageDraw, char: str, box: Tuple[int, int, int, int], rng: random.Random) -> None:
    """Procedural fallback glyph with jitter to mimic handwriting."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    stroke = max(2, w // 14)
    color = (25 + rng.randint(0, 40), 25 + rng.randint(0, 40), 35 + rng.randint(0, 30))

    def jitter(points: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        return [(x + rng.randint(-2, 2), y + rng.randint(-2, 2)) for x, y in points]

    if char in "0123456789":
        font_size = int(h * 0.75)
        font = get_font(font_size)
        bbox = draw.textbbox((0, 0), char, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = cx - tw // 2 + rng.randint(-3, 3)
        ty = cy - th // 2 + rng.randint(-2, 4)
        draw.text((tx, ty), char, fill=color, font=font)
    elif char == "+":
        draw.line(jitter([(cx - w // 4, cy), (cx + w // 4, cy)]), fill=color, width=stroke)
        draw.line(jitter([(cx, cy - h // 4), (cx, cy + h // 4)]), fill=color, width=stroke)
    elif char == "-":
        draw.line(jitter([(cx - w // 3, cy), (cx + w // 3, cy)]), fill=color, width=stroke)
    elif char == "×":
        draw.line(jitter([(cx - w // 4, cy - h // 4), (cx + w // 4, cy + h // 4)]), fill=color, width=stroke)
        draw.line(jitter([(cx + w // 4, cy - h // 4), (cx - w // 4, cy + h // 4)]), fill=color, width=stroke)
    elif char == "÷":
        draw.ellipse([cx - 3, cy - h // 4 - 3, cx + 3, cy - h // 4 + 3], fill=color)
        draw.line(jitter([(cx - w // 3, cy), (cx + w // 3, cy)]), fill=color, width=stroke)
        draw.ellipse([cx - 3, cy + h // 4 - 3, cx + 3, cy + h // 4 + 3], fill=color)
    elif char == "=":
        draw.line(jitter([(cx - w // 3, cy - h // 8), (cx + w // 3, cy - h // 8)]), fill=color, width=stroke)
        draw.line(jitter([(cx - w // 3, cy + h // 8), (cx + w // 3, cy + h // 8)]), fill=color, width=stroke)


def render_fallback_math_symbol(char: str, size: int, rng: random.Random) -> Image.Image:
    img = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    _draw_handwritten_char(draw, char, (4, 4, size - 4, size - 4), rng)
    angle = rng.uniform(-8, 8)
    img = img.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    return img


def load_math_symbol(
    char: str,
    symbol_map: Dict[str, List[Path]],
    size: int,
    rng: random.Random,
) -> Tuple[Image.Image, Optional[Path]]:
    paths = symbol_map.get(char, [])
    if paths:
        src_path = rng.choice(paths)
        src = Image.open(src_path).convert("L")
        src = ImageOps.autocontrast(src).convert("RGBA")
        src.thumbnail((size, size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (size, size), (255, 255, 255, 0))
        ox = (size - src.width) // 2 + rng.randint(-2, 2)
        oy = (size - src.height) // 2 + rng.randint(-2, 2)
        canvas.paste(src, (ox, oy), src)
        angle = rng.uniform(-6, 6)
        return canvas.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC), src_path
    return render_fallback_math_symbol(char, size, rng), None


def render_handwritten_emotion_drawing(emotion: str, size: int, rng: random.Random) -> Image.Image:
    """Child-style pencil drawing — learner-selected cue, not a real face photo."""
    img = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    pencil = (50 + rng.randint(0, 30), 50 + rng.randint(0, 30), 60 + rng.randint(0, 20), 255)
    accent = (200 + rng.randint(0, 40), 80 + rng.randint(0, 40), 40, 255)
    cx, cy = size // 2, size // 2

    def wobble_line(p1: Tuple[int, int], p2: Tuple[int, int], width: int = 2) -> None:
        pts = []
        steps = 8
        for s in range(steps + 1):
            t = s / steps
            x = int(p1[0] + t * (p2[0] - p1[0]) + rng.randint(-2, 2))
            y = int(p1[1] + t * (p2[1] - p1[1]) + rng.randint(-2, 2))
            pts.append((x, y))
        draw.line(pts, fill=pencil, width=width)

    if emotion == "happy":
        # Sun + smiley doodle
        r = size // 4
        draw.ellipse([cx - r, cy - r - 8, cx + r, cy + r - 8], outline=pencil, width=2)
        for angle in range(0, 360, 45):
            rad = math.radians(angle)
            x1 = cx + int(r * 1.1 * math.cos(rad))
            y1 = cy - 8 + int(r * 1.1 * math.sin(rad))
            x2 = cx + int(r * 1.45 * math.cos(rad))
            y2 = cy - 8 + int(r * 1.45 * math.sin(rad))
            wobble_line((x1, y1), (x2, y2), 2)
        draw.arc([cx - r // 2, cy - r // 4, cx + r // 2, cy + r // 3], 10, 170, fill=pencil, width=2)
        draw.ellipse([cx - 8, cy - r // 2 - 8, cx - 2, cy - r // 2 - 2], fill=pencil)
        draw.ellipse([cx + 2, cy - r // 2 - 8, cx + 8, cy - r // 2 - 2], fill=pencil)
    elif emotion == "sad":
        # Rain cloud
        draw.ellipse([cx - 40, cy - 30, cx + 10, cy + 10], outline=pencil, width=2)
        draw.ellipse([cx - 20, cy - 38, cx + 30, cy + 8], outline=pencil, width=2)
        draw.arc([cx - 18, cy + 2, cx + 18, cy + 28], 200, 340, fill=pencil, width=2)
        for i, dx in enumerate([-20, -5, 12, 26]):
            wobble_line((cx + dx, cy + 18 + i * 3), (cx + dx + rng.randint(-2, 2), cy + 38 + i * 4), 2)
    elif emotion == "angry":
        r = size // 3
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=accent, width=3)
        wobble_line((cx - r + 5, cy - r + 8), (cx - 5, cy - r + 18), 3)
        wobble_line((cx + r - 5, cy - r + 8), (cx + 5, cy - r + 18), 3)
        draw.line([(cx - 12, cy - 5), (cx - 4, cy - 2)], fill=pencil, width=2)
        draw.line([(cx + 12, cy - 5), (cx + 4, cy - 2)], fill=pencil, width=2)
        wobble_line((cx - 14, cy + 14), (cx + 14, cy + 10), 3)
        for _ in range(4):
            wobble_line((cx + rng.randint(-30, 30), cy - r - 5), (cx + rng.randint(-35, 35), cy - r - 20), 2)
    elif emotion == "worried":
        r = size // 3
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=pencil, width=2)
        draw.arc([cx - 10, cy - 8, cx - 2, cy], 200, 340, fill=pencil, width=2)
        draw.arc([cx + 2, cy - 8, cx + 10, cy], 200, 340, fill=pencil, width=2)
        draw.arc([cx - 10, cy + 10, cx + 10, cy + 26], 190, 350, fill=pencil, width=2)
        wobble_line((cx + r - 8, cy - r + 5), (cx + r + 5, cy - r + 18), 2)
    elif emotion == "confused":
        r = size // 3
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=pencil, width=2)
        draw.ellipse([cx - 10, cy - 8, cx - 2, cy], outline=pencil, width=2)
        draw.ellipse([cx + 4, cy - 8, cx + 12, cy], outline=pencil, width=2)
        wobble_line((cx - 8, cy + 14), (cx + 4, cy + 10), 2)
        wobble_line((cx + 4, cy + 10), (cx + 10, cy + 16), 2)
        draw.text((cx + r + 2, cy - r - 5), "?", fill=pencil, font=get_font(22))
    else:
        r = size // 3
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=pencil, width=2)
        draw.ellipse([cx - 10, cy - 8, cx - 2, cy], fill=pencil)
        draw.ellipse([cx + 4, cy - 8, cx + 12, cy], fill=pencil)
        draw.line([(cx - 12, cy + 14), (cx + 12, cy + 14)], fill=pencil, width=2)

    angle = rng.uniform(-12, 12)
    return img.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)


def load_emotion_sticker(
    emotion: str,
    emotion_map: Dict[str, List[Path]],
    size: int,
    rng: random.Random,
) -> Tuple[Image.Image, Optional[Path]]:
    paths = emotion_map.get(emotion, [])
    if paths:
        src_path = rng.choice(paths)
        src = Image.open(src_path).convert("RGBA")
        src.thumbnail((size, size), Image.Resampling.LANCZOS)
        return src, src_path
    # Simple cartoon fallback face
    img = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    cx, cy, r = size // 2, size // 2, size // 2 - 6
    face_color = (255, 220, 120, 255)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=face_color, outline=(60, 60, 60), width=2)
    eye_y = cy - r // 3
    draw.ellipse([cx - r // 2 - 8, eye_y - 6, cx - r // 2 + 8, eye_y + 6], fill=(40, 40, 40))
    draw.ellipse([cx + r // 2 - 8, eye_y - 6, cx + r // 2 + 8, eye_y + 6], fill=(40, 40, 40))
    mouth_y = cy + r // 4
    if emotion == "happy":
        draw.arc([cx - r // 2, mouth_y - 10, cx + r // 2, mouth_y + 20], 20, 160, fill=(40, 40, 40), width=3)
    elif emotion == "sad":
        draw.arc([cx - r // 2, mouth_y, cx + r // 2, mouth_y + 30], 200, 340, fill=(40, 40, 40), width=3)
    elif emotion == "angry":
        draw.line([(cx - r // 2 - 5, eye_y - 12), (cx - r // 2 + 10, eye_y - 4)], fill=(40, 40, 40), width=2)
        draw.line([(cx + r // 2 + 5, eye_y - 12), (cx + r // 2 - 10, eye_y - 4)], fill=(40, 40, 40), width=2)
        draw.line([(cx - r // 3, mouth_y + 10), (cx + r // 3, mouth_y + 5)], fill=(40, 40, 40), width=3)
    elif emotion == "worried":
        draw.arc([cx - r // 3, mouth_y, cx + r // 3, mouth_y + 15], 190, 350, fill=(40, 40, 40), width=3)
    elif emotion == "confused":
        draw.line([(cx - r // 4, mouth_y + 8), (cx + r // 4, mouth_y + 12)], fill=(40, 40, 40), width=3)
    else:
        draw.line([(cx - r // 4, mouth_y + 10), (cx + r // 4, mouth_y + 10)], fill=(40, 40, 40), width=3)
    return img, None


# ---------------------------------------------------------------------------
# Worksheet layout (original template — no copyrighted assets)
# ---------------------------------------------------------------------------

def generate_question(rng: random.Random) -> QuestionSpec:
    op_sym, op_fn = rng.choice(OPERATIONS)
    if op_sym == "+":
        a, b = rng.randint(1, 9), rng.randint(1, 9)
    elif op_sym == "-":
        a = rng.randint(3, 9)
        b = rng.randint(1, a)
    elif op_sym == "×":
        a, b = rng.randint(2, 9), rng.randint(2, 9)
    else:
        b = rng.randint(2, 9)
        a = b * rng.randint(2, 9)
    answer = op_fn(a, b)
    text = f"{a} {op_sym} {b} = ?"
    return QuestionSpec(text=text, correct_answer=answer, operation=op_sym, operands=(a, b))


def wrong_answer(correct: int, rng: random.Random) -> int:
    offsets = [-3, -2, -1, 1, 2, 3, 4]
    rng.shuffle(offsets)
    for off in offsets:
        candidate = correct + off
        if candidate >= 0 and candidate != correct:
            return candidate
    return max(0, correct + 1)


def choose_emotion(
    is_correct: bool,
    attempt_count: int,
    rng: random.Random,
) -> str:
    if is_correct and attempt_count == 1:
        weights = {"happy": 0.45, "neutral": 0.35, "confused": 0.08, "sad": 0.04, "worried": 0.04, "angry": 0.04}
    elif not is_correct and attempt_count == 1:
        weights = {"neutral": 0.35, "confused": 0.35, "happy": 0.08, "sad": 0.08, "worried": 0.08, "angry": 0.06}
    else:
        weights = {"sad": 0.25, "worried": 0.25, "angry": 0.20, "confused": 0.15, "neutral": 0.10, "happy": 0.05}
    labels, probs = zip(*weights.items())
    return rng.choices(labels, weights=probs, k=1)[0]


def assign_support_and_feedback(
    is_correct: bool,
    emotion: str,
    attempt_count: int,
    has_crossout: bool,
    has_eraser_marks: bool,
) -> Tuple[str, str, str, str]:
    negative_emotions = {"sad", "angry", "worried"}
    confused = emotion == "confused"

    if (
        (not is_correct and attempt_count >= 2 and emotion in negative_emotions)
        or ((has_crossout or has_eraser_marks) and attempt_count >= 3)
    ):
        support = "high"
    elif (not is_correct) or confused or (emotion == "sad") or attempt_count == 2:
        support = "medium"
    elif is_correct and emotion in {"happy", "neutral"} and attempt_count == 1:
        support = "low"
    else:
        support = "medium"

    if support == "low":
        fb_type = "praise"
    elif is_correct and confused:
        fb_type = "step_by_step_help"
    elif support == "medium" and not is_correct and attempt_count == 1:
        fb_type = "gentle_hint"
    elif support == "medium" and attempt_count == 2:
        fb_type = "step_by_step_help"
    elif support == "high" and attempt_count >= 3:
        fb_type = "pause_and_retry"
    elif has_crossout or has_eraser_marks:
        fb_type = "rewrite_clearly"
    else:
        fb_type = "gentle_hint"

    confidence = "high" if is_correct and attempt_count == 1 else ("medium" if attempt_count == 2 else "low")
    return support, fb_type, FEEDBACK_MESSAGES[fb_type], confidence


def draw_worksheet_template(
    student_name: str,
    questions: Sequence[QuestionSpec],
    target_idx: int,
    section_title: str,
    rng: random.Random,
    paper_style: str = "plain",
) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Original 2-column school-style layout (not copied from any publisher)."""
    img = create_paper_background(CANVAS_W, CANVAS_H, paper_style, rng)
    draw = ImageDraw.Draw(img)

    title_font = get_font(28, bold=True)
    section_font = get_font(22, bold=True)
    header_font = get_font(18)
    body_font = get_font(20)
    small_font = get_font(14)
    num_font = get_font(16, bold=True)

    draw.line([(40, 38), (280, 38)], fill=(80, 80, 80), width=1)
    draw.text((40, 12), "Name", fill=(100, 100, 100), font=small_font)
    draw.text((48, 18), student_name, fill=(30, 30, 30), font=header_font)

    draw.line([(520, 38), (720, 38)], fill=(80, 80, 80), width=1)
    draw.text((520, 12), "Date", fill=(100, 100, 100), font=small_font)

    draw.text((40, 52), TITLE, fill=(25, 55, 95), font=title_font)
    draw.text((40, 88), section_title, fill=(60, 90, 130), font=section_font)
    draw.text((40, 118), "Solve each problem. Write your answer in the box.", fill=(70, 70, 70), font=small_font)

    draw.rounded_rectangle([620, 50, 760, 95], radius=8, outline=(140, 160, 190), width=2, fill=(235, 242, 252))
    draw.text((638, 58), "Practice", fill=(50, 80, 120), font=small_font)
    draw.text((638, 74), "Sheet", fill=(50, 80, 120), font=header_font)

    draw.line([(30, 145), (CANVAS_W - 30, 145)], fill=(190, 190, 190), width=1)

    regions: Dict[str, Tuple[int, int, int, int]] = {}
    cols = [(40, 380), (410, 750)]
    row_h = 118
    start_y = 158

    for i, q in enumerate(questions):
        col_idx = i % 2
        row_idx = i // 2
        x_left, x_right = cols[col_idx]
        y = start_y + row_idx * row_h

        badge_cx, badge_cy = x_left + 14, y + 22
        draw.ellipse([badge_cx - 14, badge_cy - 14, badge_cx + 14, badge_cy + 14], fill=(255, 210, 220))
        draw.text((badge_cx - 5, badge_cy - 10), str(i + 1), fill=(60, 30, 40), font=num_font)

        draw.text((x_left + 34, y + 8), q.text, fill=(20, 20, 20), font=body_font)

        box_x0 = x_left + 34
        box_y0 = y + 42
        box_x1 = min(box_x0 + 90, x_right - 10)
        box_y1 = box_y0 + 52
        box = (box_x0, box_y0, box_x1, box_y1)
        draw.rectangle(box, outline=(150, 150, 150), width=2, fill=(255, 255, 255))
        regions.setdefault("answer_boxes", {})[i] = box
        if i == target_idx:
            regions["answer_box"] = box
            regions["scratch_area"] = (x_right - 55, y + 8, x_right, y + 55)

    footer_y0 = FOOTER_TOP
    draw.line([(30, footer_y0 - 8), (CANVAS_W - 30, footer_y0 - 8)], fill=(190, 190, 190), width=1)
    draw.rounded_rectangle(
        [30, footer_y0, CANVAS_W - 30, CANVAS_H - 35],
        radius=6,
        outline=(160, 175, 200),
        width=2,
        fill=(245, 248, 252),
    )
    draw.text(
        (50, footer_y0 + 12),
        "How do I feel about today's maths?",
        fill=(35, 55, 85),
        font=get_font(20, bold=True),
    )
    draw.text(
        (50, footer_y0 + 42),
        "Draw or place a sticker below (learner-selected — not a medical assessment).",
        fill=(110, 110, 110),
        font=small_font,
    )
    regions["emotion_area"] = (280, footer_y0 + 55, 520, footer_y0 + 155)

    note = "Synthetic practice sheet for AI Zen Tutor research. Original template — not a commercial worksheet."
    draw.text((50, CANVAS_H - 28), note, fill=(130, 130, 130), font=get_font(11))
    return img, regions


def answer_to_chars(answer: int) -> List[str]:
    return list(str(answer))


def compose_handwritten_answer(
    answer: int,
    symbol_map: Dict[str, List[Path]],
    rng: random.Random,
    box: Tuple[int, int, int, int],
    placement: str = "in_box",
) -> Tuple[Image.Image, Tuple[int, int, int, int], Tuple[int, int], List[str]]:
    """Build answer strip; return layer, crop, paste offset, and source file paths."""
    x0, y0, x1, y1 = box
    chars = answer_to_chars(answer)
    glyph_size = min(48, max(28, (y1 - y0) - 8))
    glyphs: List[Image.Image] = []
    source_files: List[str] = []
    for ch in chars:
        g, src = load_math_symbol(ch, symbol_map, glyph_size, rng)
        glyphs.append(g)
        if src is not None:
            source_files.append(str(src.as_posix()))

    strip = Image.new("RGBA", (x1 - x0 - 20, y1 - y0 - 10), (255, 255, 255, 0))
    cursor = 8
    for g in glyphs:
        strip.paste(g, (cursor, (strip.height - g.height) // 2), g)
        cursor += g.width + rng.randint(2, 8)

    canvas = Image.new("RGBA", (x1 - x0, y1 - y0), (255, 255, 255, 0))
    ox = 10 + rng.randint(0, 8)
    oy = (canvas.height - strip.height) // 2 + rng.randint(-3, 3)
    canvas.paste(strip, (ox, oy), strip)
    inner_crop = (ox, oy, ox + strip.width, oy + strip.height)

    if placement == "outside_box":
        paste_offset = (rng.randint(-8, 22), rng.randint(-18, 16))
    else:
        paste_offset = (0, 0)
    return canvas, inner_crop, paste_offset, source_files


def add_scribble(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    rng: random.Random,
    heavy: bool = False,
    placement: str = "in_box",
) -> Tuple[int, int, int, int]:
    """Draw scribble lines; return absolute crop bounds of the scribble area."""
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    ox, oy = (0, 0)
    if placement == "outside_box":
        ox = rng.randint(-10, 30)
        oy = rng.randint(-20, 18)
    px = rng.randint(x0 + 4, max(x0 + 4, x1 - 4)) + ox
    py = rng.randint(y0 + 4, max(y0 + 4, y1 - 4)) + oy
    n_lines = rng.randint(8, 14) if heavy else rng.randint(3, 6)
    color = (80 + rng.randint(0, 60), 80 + rng.randint(0, 60), 80 + rng.randint(0, 60))
    min_x, min_y, max_x, max_y = px, py, px, py
    for _ in range(n_lines):
        nx = px + rng.randint(-22, 22)
        ny = py + rng.randint(-16, 16)
        draw.line([(px, py), (nx, ny)], fill=color, width=rng.randint(1, 2))
        min_x, min_y = min(min_x, nx), min(min_y, ny)
        max_x, max_y = max(max_x, nx), max(max_y, ny)
        px, py = nx, ny
    pad = 6
    return (min_x - pad, min_y - pad, max_x + pad, max_y + pad)


def plan_answer_renders(
    n_questions: int,
    target_idx: int,
    questions: Sequence[QuestionSpec],
    target_answer: int,
    rng: random.Random,
) -> Tuple[List[AnswerRender], str, bool, bool]:
    """
    Plan which questions get answers and how the target answer is placed.
    Returns renders, target_placement label, wrong_box flag, scribble flag.
    """
    count_weights = {
        3: [0.15, 0.30, 0.55],
        4: [0.12, 0.22, 0.38, 0.28],
        5: [0.10, 0.18, 0.28, 0.28, 0.16],
    }
    w = count_weights.get(n_questions, [0.2] * n_questions)
    n_answered = rng.choices(list(range(1, n_questions + 1)), weights=w[:n_questions], k=1)[0]

    others = [i for i in range(n_questions) if i != target_idx]
    rng.shuffle(others)
    answered = {target_idx, *others[: max(0, n_answered - 1)]}

    target_style = rng.choices(
        ["in_box", "outside_box", "wrong_box", "scribble"],
        weights=[0.48, 0.17, 0.13, 0.22],
        k=1,
    )[0]
    wrong_box = target_style == "wrong_box"
    scribble_target = target_style == "scribble"
    wrong_box_idx: Optional[int] = None
    if wrong_box and len(answered) > 1:
        wrong_box_idx = rng.choice([i for i in answered if i != target_idx])
    elif wrong_box and others:
        wrong_box_idx = rng.choice(others)

    renders: List[AnswerRender] = []

    if scribble_target:
        renders.append(
            AnswerRender(target_idx, target_idx, "scribble", None, "in_box", True)
        )
    elif wrong_box and wrong_box_idx is not None:
        renders.append(
            AnswerRender(
                target_idx, wrong_box_idx, "digits", target_answer, "in_box", True
            )
        )
        if rng.random() < 0.55:
            renders.append(
                AnswerRender(target_idx, target_idx, "scribble", None, "in_box", False)
            )
    else:
        placement = "outside_box" if target_style == "outside_box" else "in_box"
        renders.append(
            AnswerRender(
                target_idx, target_idx, "digits", target_answer, placement, True
            )
        )

    for i in sorted(answered):
        if i == target_idx:
            continue
        if rng.random() < 0.12:
            pl = rng.choice(["in_box", "outside_box"])
            renders.append(AnswerRender(i, i, "scribble", None, pl, False))
            continue
        ans = (
            questions[i].correct_answer
            if rng.random() < 0.82
            else wrong_answer(questions[i].correct_answer, rng)
        )
        pl = rng.choices(
            ["in_box", "outside_box"],
            weights=[0.78, 0.22],
            k=1,
        )[0]
        if rng.random() < 0.08 and others:
            wrong_dest = rng.choice([j for j in answered if j != i] or [target_idx])
            renders.append(AnswerRender(i, wrong_dest, "digits", ans, "in_box", False))
        else:
            renders.append(AnswerRender(i, i, "digits", ans, pl, False))

    placement_label = target_style
    if wrong_box and wrong_box_idx is None:
        placement_label = "in_box"
    return renders, placement_label, wrong_box and wrong_box_idx is not None, scribble_target


def apply_answer_render(
    worksheet: Image.Image,
    render: AnswerRender,
    answer_boxes: Dict[int, Tuple[int, int, int, int]],
    symbol_map: Dict[str, List[Path]],
    rng: random.Random,
) -> Tuple[Optional[Tuple[int, int, int, int]], List[str]]:
    """Draw one answer/scribble; return (target crop, source symbol paths if target)."""
    box = answer_boxes[render.render_box_idx]
    if render.content == "scribble":
        crop = add_scribble(worksheet, box, rng, heavy=render.is_target, placement=render.placement)
        return (crop, []) if render.is_target else (None, [])

    assert render.answer_value is not None
    layer, inner, paste_off, source_files = compose_handwritten_answer(
        render.answer_value, symbol_map, rng, box, render.placement
    )
    bx, by = box[0] + paste_off[0], box[1] + paste_off[1]
    ws = worksheet.convert("RGBA")
    ws.paste(layer, (bx, by), layer)
    worksheet.paste(ws.convert("RGB"))
    ix0, iy0, ix1, iy1 = inner
    abs_crop = (bx + ix0, by + iy0, bx + ix1, by + iy1)
    if render.is_target:
        return abs_crop, source_files
    return None, []


def add_eraser_marks(img: Image.Image, box: Tuple[int, int, int, int], rng: random.Random) -> None:
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    x0, y0, x1, y1 = box
    for _ in range(rng.randint(2, 5)):
        ex0 = rng.randint(x0, max(x0, x1 - 60))
        ey0 = rng.randint(y0, max(y0, y1 - 20))
        ex1 = ex0 + rng.randint(30, 80)
        ey1 = ey0 + rng.randint(10, 25)
        draw.ellipse([ex0, ey0, ex1, ey1], fill=(200, 200, 200, 90))
    img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))


def add_crossout(img: Image.Image, box: Tuple[int, int, int, int], rng: random.Random) -> None:
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    pad = 8
    y = rng.randint(y0 + pad, y1 - pad)
    draw.line([(x0 + pad, y), (x1 - pad, y + rng.randint(-4, 4))], fill=(180, 40, 40), width=3)


def add_repeated_attempt(
    img: Image.Image,
    answer: int,
    symbol_map: Dict[str, List[Path]],
    box: Tuple[int, int, int, int],
    rng: random.Random,
) -> None:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    comp, _, _, _ = compose_handwritten_answer(answer, symbol_map, rng, (0, 0, w, h // 2))
    layer = img.convert("RGBA")
    layer.paste(comp, (x0, y0), comp)
    img.paste(layer.convert("RGB"))


def pick_section_title(target: QuestionSpec, rng: random.Random) -> str:
    mapping = {
        "+": SECTION_TITLES[0],
        "-": SECTION_TITLES[0],
        "×": SECTION_TITLES[1],
        "÷": SECTION_TITLES[2],
    }
    return mapping.get(target.operation, rng.choice(SECTION_TITLES))


def add_scratch_work(
    img: Image.Image,
    question: QuestionSpec,
    symbol_map: Dict[str, List[Path]],
    scratch_area: Tuple[int, int, int, int],
    rng: random.Random,
) -> None:
    """Optional margin scratch work using handwritten symbol images."""
    a, b = question.operands
    op_char = question.operation
    expr_chars = list(str(a)) + [op_char] + list(str(b)) + ["="] + list(str(question.correct_answer))
    x0, y0, x1, y1 = scratch_area
    glyph_size = 22
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    cursor = x0
    cy = y0 + (y1 - y0 - glyph_size) // 2
    for ch in expr_chars:
        g, _ = load_math_symbol(ch, symbol_map, glyph_size, rng)
        layer.paste(g, (cursor, cy + rng.randint(-2, 2)), g)
        cursor += max(8, g.width - 4)
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"))


def paste_emotion_cue(
    img: Image.Image,
    emotion: str,
    emotion_mode: str,
    emotion_map: Dict[str, List[Path]],
    region: Tuple[int, int, int, int],
    rng: random.Random,
) -> Tuple[Image.Image, Tuple[int, int, int, int], str]:
    x0, y0, x1, y1 = region
    cue_size = min(x1 - x0, y1 - y0) - 8
    sticker_file = ""
    if emotion_mode == "sticker":
        cue, src = load_emotion_sticker(emotion, emotion_map, cue_size, rng)
        if src is not None:
            sticker_file = str(src.as_posix())
    else:
        cue = render_handwritten_emotion_drawing(emotion, cue_size, rng)
        sticker_file = "procedural_drawing"

    layer = img.convert("RGBA")
    px = x0 + (x1 - x0 - cue.width) // 2
    py = y0 + (y1 - y0 - cue.height) // 2
    layer.paste(cue, (px, py), cue)
    img.paste(layer.convert("RGB"))
    crop = (px, py, px + cue.width, py + cue.height)
    return cue, crop, sticker_file


def generate_sample(
    idx: int,
    symbol_map: Dict[str, List[Path]],
    emotion_map: Dict[str, List[Path]],
    rng: random.Random,
    output_dirs: Dict[str, Path],
    real_world_augment: bool = False,
    math_dir: str = "",
    emotion_dir: str = "",
) -> SampleRecord:
    sample_id = f"sample_{idx:06d}"
    student = f"Student_{rng.randint(1, 200):03d}"

    n_questions = rng.randint(3, 5)
    questions = [generate_question(rng) for _ in range(n_questions)]
    target_idx = rng.randint(0, n_questions - 1)
    target_q = questions[target_idx]

    is_correct = rng.random() < 0.55
    attempt_count = 1 if is_correct else rng.choices([1, 2, 3], weights=[0.45, 0.35, 0.20], k=1)[0]
    student_answer = target_q.correct_answer if is_correct else wrong_answer(target_q.correct_answer, rng)

    renders, target_placement, has_wrong_box, has_scribble_target = plan_answer_renders(
        n_questions, target_idx, questions, student_answer, rng
    )
    if has_scribble_target:
        is_correct = False

    num_answered = len({r.question_idx for r in renders})

    has_eraser = attempt_count >= 2 and rng.random() < 0.55
    has_crossout = attempt_count >= 2 and rng.random() < 0.45
    has_repeated = attempt_count >= 3 and rng.random() < 0.50 and not has_scribble_target

    emotion = choose_emotion(is_correct, attempt_count, rng)
    emotion_mode = rng.choice(["sticker", "drawing"])
    section_title = pick_section_title(target_q, rng)
    support, fb_type, fb_msg, confidence = assign_support_and_feedback(
        is_correct, emotion, attempt_count, has_crossout, has_eraser
    )

    paper_style, paper_tags = pick_paper_style(rng, real_world_augment)
    worksheet, regions = draw_worksheet_template(
        student, questions, target_idx, section_title, rng, paper_style=paper_style
    )
    answer_boxes = regions["answer_boxes"]
    answer_box = regions["answer_box"]
    emotion_area = regions["emotion_area"]

    if rng.random() < 0.55 and "scratch_area" in regions:
        add_scratch_work(worksheet, target_q, symbol_map, regions["scratch_area"], rng)

    if has_eraser:
        add_eraser_marks(worksheet, answer_box, rng)
    if has_repeated:
        prev_wrong = wrong_answer(target_q.correct_answer, rng)
        add_repeated_attempt(worksheet, prev_wrong, symbol_map, answer_box, rng)
    if has_crossout and not has_repeated:
        add_crossout(worksheet, answer_box, rng)

    math_crop_abs: Optional[Tuple[int, int, int, int]] = None
    target_symbol_files: List[str] = []
    for render in renders:
        crop, src_files = apply_answer_render(worksheet, render, answer_boxes, symbol_map, rng)
        if render.is_target and crop is not None:
            math_crop_abs = crop
        if render.is_target and src_files:
            target_symbol_files = src_files
    if math_crop_abs is None:
        math_crop_abs = answer_box

    _, emotion_crop_abs, emotion_sticker_file = paste_emotion_cue(
        worksheet, emotion, emotion_mode, emotion_map, emotion_area, rng
    )

    augment_tags = list(paper_tags)
    worksheet, capture_tags = apply_capture_augmentations(
        worksheet, rng, enabled=real_world_augment
    )
    augment_tags.extend(capture_tags)

    ws_path = output_dirs["worksheets"] / f"{sample_id}.png"
    math_path = output_dirs["math_crops"] / f"{sample_id}_math.png"
    emo_path = output_dirs["emotion_crops"] / f"{sample_id}_emotion.png"

    worksheet.save(ws_path)

    math_crop = extract_crop(worksheet, math_crop_abs, MATH_CROP_SIZE)
    emo_crop = extract_crop(worksheet, emotion_crop_abs, EMOTION_CROP_SIZE)
    if real_world_augment:
        math_crop, math_extra = apply_math_crop_augment(math_crop, rng)
        augment_tags.extend(math_extra)
    math_crop.save(math_path)
    emo_crop.save(emo_path)

    augment_str = tags_to_string(augment_tags)

    math_label = str(student_answer)
    return SampleRecord(
        sample_id=sample_id,
        worksheet_image_path=str(ws_path.relative_to(output_dirs["root"])).replace("\\", "/"),
        math_crop_path=str(math_path.relative_to(output_dirs["root"])).replace("\\", "/"),
        emotion_crop_path=str(emo_path.relative_to(output_dirs["root"])).replace("\\", "/"),
        question_text=target_q.text,
        correct_answer=target_q.correct_answer,
        student_answer=student_answer,
        is_correct=is_correct,
        math_label=math_label,
        emotion_label=emotion,
        emotion_mode=emotion_mode,
        section_title=section_title,
        attempt_count=attempt_count,
        has_crossout=has_crossout,
        has_eraser_marks=has_eraser,
        has_repeated_attempt=has_repeated,
        confidence_group=confidence,
        support_level=support,
        feedback_type=fb_type,
        feedback_message=fb_msg,
        augmentation_tags=augment_str,
        num_questions_on_sheet=n_questions,
        num_questions_answered=num_answered,
        target_placement=target_placement,
        has_wrong_box_mistake=has_wrong_box,
        has_scribble_instead_of_answer=has_scribble_target,
        raw_data_math_dir=math_dir,
        raw_data_emotion_dir=emotion_dir,
        emotion_sticker_file=emotion_sticker_file,
        target_symbol_files="|".join(target_symbol_files),
    )


def extract_crop(img: Image.Image, box: Tuple[int, int, int, int], size: int) -> Image.Image:
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.width, x1), min(img.height, y1)
    crop = img.crop((x0, y0, x1, y1))
    if crop.width == 0 or crop.height == 0:
        crop = Image.new("RGB", (size, size), (255, 255, 255))
    else:
        crop = crop.resize((size, size), Image.Resampling.LANCZOS)
    return crop


def crop_and_save(img: Image.Image, box: Tuple[int, int, int, int], path: Path, size: int) -> None:
    extract_crop(img, box, size).save(path)


# ---------------------------------------------------------------------------
# Deep learning preprocessing helpers
# ---------------------------------------------------------------------------

def preprocess_for_dl(
    image_path: Path,
    size: Tuple[int, int],
    grayscale_to_rgb: bool = False,
    normalize: bool = True,
) -> np.ndarray:
    img = Image.open(image_path)
    if grayscale_to_rgb:
        img = img.convert("L").convert("RGB")
    else:
        img = img.convert("RGB")
    img = img.resize(size, Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32)
    if normalize:
        arr = arr / 255.0
    return arr


def records_to_dataframe(records: List[SampleRecord]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in records])


def split_and_save_csv(df: pd.DataFrame, output_dir: Path, seed: int, ratios: Tuple[float, float, float]) -> None:
    train_r, val_r, test_r = ratios
    assert abs(train_r + val_r + test_r - 1.0) < 1e-6

    stratify = df["support_level"] if df["support_level"].value_counts().min() >= 2 else None
    train_df, temp_df = train_test_split(
        df, test_size=(1 - train_r), random_state=seed, stratify=stratify
    )
    relative_val = val_r / (val_r + test_r)
    stratify_temp = temp_df["support_level"] if temp_df["support_level"].value_counts().min() >= 2 else None
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - relative_val), random_state=seed, stratify=stratify_temp
    )

    df.to_csv(output_dir / "labels.csv", index=False)
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)


def build_summary(df: pd.DataFrame, splits: Dict[str, int]) -> dict:
    return {
        "total_samples": int(len(df)),
        "num_math_classes": int(df["math_label"].nunique()),
        "num_emotion_classes": int(df["emotion_label"].nunique()),
        "math_label_distribution": df["math_label"].value_counts().to_dict(),
        "emotion_label_distribution": df["emotion_label"].value_counts().to_dict(),
        "emotion_mode_distribution": df["emotion_mode"].value_counts().to_dict(),
        "support_level_distribution": df["support_level"].value_counts().to_dict(),
        "feedback_type_distribution": df["feedback_type"].value_counts().to_dict(),
        "correct_answer_rate": float(df["is_correct"].mean()),
        "train_val_test_counts": splits,
        "augmentation_tag_counts": _count_augmentation_tags(df),
        "real_world_augment_enabled": "augmentation_tags" in df.columns,
        "stage1_math_classes": list(STAGE1_MATH_CLASSES),
        "stage2_emotion_classes": list(STAGE2_EMOTION_CLASSES),
        "raw_data_aligned": True,
        "target_placement_distribution": (
            df["target_placement"].value_counts().to_dict() if "target_placement" in df.columns else {}
        ),
        "num_questions_answered_distribution": (
            df["num_questions_answered"].value_counts().sort_index().to_dict()
            if "num_questions_answered" in df.columns else {}
        ),
        "ethical_note": (
            "Synthetic dataset for academic deep learning experimentation. "
            "Emotion images are learner-selected sticker cues only — not real "
            "emotion detection or medical/psychological diagnosis."
        ),
    }


def _count_augmentation_tags(df: pd.DataFrame) -> dict:
    if "augmentation_tags" not in df.columns:
        return {}
    counts: Dict[str, int] = {}
    for cell in df["augmentation_tags"].fillna("clean"):
        for tag in str(cell).split("|"):
            tag = tag.strip()
            if tag:
                counts[tag] = counts.get(tag, 0) + 1
    return counts


def create_preview_grid(
    output_dir: Path,
    df: pd.DataFrame,
    n: int = 12,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    sample_ids = df["sample_id"].tolist()
    chosen = rng.sample(sample_ids, min(n, len(sample_ids)))

    fig, axes = plt.subplots(4, 6, figsize=(18, 12))
    fig.suptitle("AI Zen Worksheet Dataset v2 Preview (with real-world augmentations)", fontsize=14, fontweight="bold")

    for i, sid in enumerate(chosen):
        row, col_base = divmod(i, 3)
        col = col_base * 2
        ws = output_dir / "worksheet_images" / f"{sid}.png"
        math_c = output_dir / "cropped_math_answers" / f"{sid}_math.png"
        emo_c = output_dir / "cropped_emotion_stickers" / f"{sid}_emotion.png"
        meta = df[df["sample_id"] == sid].iloc[0]

        axes[row, col].imshow(Image.open(ws))
        axes[row, col].set_title(
            f"{sid}\n{meta.get('augmentation_tags', 'clean')}",
            fontsize=6,
        )
        axes[row, col].axis("off")

        combined = Image.new("RGB", (MATH_CROP_SIZE + EMOTION_CROP_SIZE, EMOTION_CROP_SIZE), (240, 240, 240))
        combined.paste(Image.open(math_c), (0, 0))
        combined.paste(Image.open(emo_c), (MATH_CROP_SIZE, 0))
        axes[row, col + 1].imshow(combined)
        axes[row, col + 1].set_title(
            f"ans={meta['student_answer']} ({'OK' if meta['is_correct'] else 'X'}) | "
            f"{meta['emotion_label']} ({meta['emotion_mode']}) | {meta['support_level']}",
            fontsize=7,
        )
        axes[row, col + 1].axis("off")

    for ax in axes.flat:
        if not ax.has_data():
            ax.axis("off")

    preview_path = output_dir / "preview_grid.png"
    plt.tight_layout()
    plt.savefig(preview_path, dpi=150, bbox_inches="tight")
    plt.close()
    return preview_path


def create_augment_examples_preview(output_dir: Path, df: pd.DataFrame) -> Optional[Path]:
    """Show one worksheet per distinct augmentation tag (when available)."""
    if "augmentation_tags" not in df.columns:
        return None

    examples: Dict[str, str] = {}
    for _, row in df.iterrows():
        for tag in str(row["augmentation_tags"]).split("|"):
            tag = tag.strip()
            if tag and tag not in examples and tag != "clean":
                examples[tag] = row["sample_id"]
        if len(examples) >= 8:
            break

    if not examples:
        return None

    n = len(examples)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows * cols == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    for ax, (tag, sid) in zip(axes.flat, examples.items()):
        ws = output_dir / "worksheet_images" / f"{sid}.png"
        ax.imshow(Image.open(ws))
        ax.set_title(tag.replace("_", " "), fontsize=10)
        ax.axis("off")

    for ax in axes.flat[len(examples) :]:
        ax.axis("off")

    out = output_dir / "preview_augment_examples.png"
    fig.suptitle("Real-world capture augmentation examples", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def write_generation_info(output_dir: Path, summary: dict, cfg: GenerationConfig) -> None:
    """Persist run parameters alongside dataset_summary.json (README is maintained manually)."""
    info = {
        **summary,
        "generation": {
            "seed": cfg.seed,
            "num_samples_requested": cfg.num_samples,
            "preview_only": cfg.preview_only,
            "real_world_augment": cfg.real_world_augment,
            "math_symbols_dir": str(cfg.math_symbols_dir) if cfg.math_symbols_dir else None,
            "emotion_dir": str(cfg.emotion_dir) if cfg.emotion_dir else None,
            "stage1_math_classes": list(STAGE1_MATH_CLASSES),
            "stage2_emotion_classes": list(STAGE2_EMOTION_CLASSES),
            "data_lineage": (
                "Stage 3 worksheets composited from Raw_data math symbols + OpenMoji "
                "— same sources as Stage 1 & 2 model training."
            ),
        },
    }
    with open(output_dir / "generation_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def setup_output_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "worksheets": root / "worksheet_images",
        "math_crops": root / "cropped_math_answers",
        "emotion_crops": root / "cropped_emotion_stickers",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def prepare_datasets(cfg: GenerationConfig) -> Tuple[Dict[str, List[Path]], Dict[str, List[Path]], str, str]:
    raw_data = Path("Raw_data")
    math_dir = cfg.math_symbols_dir
    emotion_dir = cfg.emotion_dir

    if math_dir is None:
        default_math = raw_data / "Maths Handwritten" / "dataset"
        if default_math.exists():
            math_dir = default_math

    if emotion_dir is None and raw_data.exists():
        if find_openmoji_png_root(raw_data) or any((raw_data / e).is_dir() for e in EMOTION_CLASSES):
            emotion_dir = raw_data

    cache_root = Path("data_cache")
    if cfg.auto_fetch_openmoji and (emotion_dir is None or sum(
        len(v) for v in discover_emotion_images(Path(emotion_dir)).values()
    ) == 0):
        print("Fetching OpenMoji emotion subset...")
        emotion_dir = fetch_openmoji_subset(cache_root / "openmoji")

    symbol_map = discover_math_symbol_images(Path(math_dir) if math_dir else Path("_missing_"))
    emotion_map = discover_emotion_images(Path(emotion_dir) if emotion_dir else Path("_missing_"))

    loaded_math = sum(len(v) for v in symbol_map.values())
    loaded_emo = sum(len(v) for v in emotion_map.values())
    print(f"  Math symbols dir:  {math_dir}")
    print(f"  Emotion dir:       {emotion_dir}")
    print(f"  Math symbol images loaded: {loaded_math} ({sum(1 for v in symbol_map.values() if v)} classes)")
    print(f"  Emotion images loaded: {loaded_emo} ({sum(1 for v in emotion_map.values() if v)} classes)")
    if loaded_math == 0:
        print("  [info] No math symbol folder found — using procedural handwriting fallbacks.")
    if loaded_emo == 0:
        print("  [info] No emotion folder found — using cartoon face fallbacks.")

    return symbol_map, emotion_map, str(math_dir or ""), str(emotion_dir or "")


def run_generation(cfg: GenerationConfig) -> None:
    rng = random.Random(cfg.seed)
    np.random.seed(cfg.seed)

    output_dir = cfg.output_dir
    if output_dir.exists() and cfg.preview_only:
        shutil.rmtree(output_dir)
    output_dirs = setup_output_dirs(output_dir)

    symbol_map, emotion_map, math_dir_str, emotion_dir_str = prepare_datasets(cfg)
    n = 12 if cfg.preview_only else cfg.num_samples

    print(f"\nGenerating {n} synthetic worksheet samples...")
    records: List[SampleRecord] = []
    for i in range(1, n + 1):
        rec = generate_sample(
            i,
            symbol_map,
            emotion_map,
            rng,
            output_dirs,
            cfg.real_world_augment,
            math_dir_str,
            emotion_dir_str,
        )
        records.append(rec)
        if i % max(1, n // 10) == 0 or i == n:
            print(f"  Progress: {i}/{n}")

    df = records_to_dataframe(records)
    split_and_save_csv(df, output_dir, cfg.seed, (cfg.train_ratio, cfg.val_ratio, cfg.test_ratio))

    train_n = len(pd.read_csv(output_dir / "train.csv"))
    val_n = len(pd.read_csv(output_dir / "val.csv"))
    test_n = len(pd.read_csv(output_dir / "test.csv"))
    summary = build_summary(df, {"train": train_n, "val": val_n, "test": test_n})

    with open(output_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    preview_path = create_preview_grid(output_dir, df, n=min(12, len(df)), seed=cfg.seed)
    augment_preview = create_augment_examples_preview(output_dir, df)
    write_generation_info(output_dir, summary, cfg)

    print(f"\nDone! Output: {output_dir.resolve()}")
    print(f"  labels.csv          — {len(df)} rows")
    print(f"  preview_grid.png    — {preview_path}")
    if augment_preview:
        print(f"  preview_augment_examples.png — {augment_preview}")
    print(f"  dataset_summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AI Zen synthetic worksheet dataset")
    parser.add_argument("--output_dir", type=Path, default=Path("AI_Zen_Worksheet_Dataset"))
    parser.add_argument("--math_symbols_dir", type=Path, default=None)
    parser.add_argument("--emotion_dir", type=Path, default=None)
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview_only", action="store_true")
    parser.add_argument("--real_world_augment", action="store_true", help="Simulate blur, lighting, paper texture, etc.")
    parser.add_argument("--no_fetch_openmoji", action="store_true")
    args = parser.parse_args()

    cfg = GenerationConfig(
        output_dir=args.output_dir,
        math_symbols_dir=args.math_symbols_dir,
        emotion_dir=args.emotion_dir,
        num_samples=args.num_samples,
        seed=args.seed,
        preview_only=args.preview_only,
        real_world_augment=args.real_world_augment,
        auto_fetch_openmoji=not args.no_fetch_openmoji,
    )
    run_generation(cfg)


if __name__ == "__main__":
    main()
