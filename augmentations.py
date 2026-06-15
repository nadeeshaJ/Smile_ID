"""
Real-world capture augmentations for synthetic worksheet images.

Simulates phone-camera / classroom conditions (blur, lighting, paper texture, etc.)
for robustness testing. These are synthetic degradations — not medical labels.
"""

from __future__ import annotations

import random
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps


def create_paper_background(
    width: int,
    height: int,
    paper_style: str,
    rng: random.Random,
) -> Image.Image:
    """Original paper textures — lined or graph — not copied from publishers."""
    base = (252, 251, 247)
    if paper_style == "lined":
        base = (253, 251, 248)
    elif paper_style == "graph":
        base = (250, 252, 250)

    img = Image.new("RGB", (width, height), base)
    draw = ImageDraw.Draw(img)

    if paper_style == "lined":
        for y in range(50, height - 40, 26):
            draw.line([(25, y), (width - 25, y)], fill=(210, 218, 235), width=1)
        draw.line([(55, 40), (55, height - 40)], fill=(230, 180, 180), width=1)
    elif paper_style == "graph":
        step = 18
        grid_color = (215, 225, 215)
        for x in range(20, width - 20, step):
            draw.line([(x, 20), (x, height - 20)], fill=grid_color, width=1)
        for y in range(20, height - 20, step):
            draw.line([(20, y), (width - 20, y)], fill=grid_color, width=1)

    return img


def _pil_to_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _cv_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def apply_blur(img: Image.Image, rng: random.Random, strength: str = "medium") -> Image.Image:
    radius = {"light": 0.8, "medium": 1.4, "strong": 2.2}[strength]
    radius *= rng.uniform(0.85, 1.15)
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_poor_illumination(img: Image.Image, rng: random.Random) -> Image.Image:
    """Uneven lighting / shadow corner (simulated capture)."""
    arr = _pil_to_cv(img).astype(np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    corner = rng.choice(["tl", "br", "left", "right"])
    if corner == "tl":
        dist = np.sqrt((xx / w) ** 2 + (yy / h) ** 2)
    elif corner == "br":
        dist = np.sqrt(((w - xx) / w) ** 2 + ((h - yy) / h) ** 2)
    elif corner == "left":
        dist = xx / w
    else:
        dist = (w - xx) / w

    shade = 0.55 + 0.45 * np.clip(dist * 1.2, 0, 1)
    if rng.random() < 0.5:
        arr *= shade[..., None]
    else:
        arr *= (1.05 - 0.35 * (1 - shade))[..., None]

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr)
    gamma = rng.uniform(0.75, 1.25)
    garr = np.power(np.array(out, dtype=np.float32) / 255.0, gamma)
    return Image.fromarray(np.clip(garr * 255, 0, 255).astype(np.uint8))


def apply_color_cast(img: Image.Image, rng: random.Random) -> Image.Image:
    """Blue or purple pen / paper tint."""
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    cast = rng.choice(["blue_ink", "warm_paper", "cool_scan"])
    if cast == "blue_ink":
        arr[:, :, 0] *= 0.92
        arr[:, :, 2] *= 1.08
    elif cast == "warm_paper":
        arr[:, :, 0] *= 1.04
        arr[:, :, 1] *= 1.02
        arr[:, :, 2] *= 0.94
    else:
        arr[:, :, 0] *= 0.96
        arr[:, :, 2] *= 1.05
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def apply_noise(img: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    sigma = rng.uniform(4, 12)
    noise = np.random.normal(0, sigma, arr.shape)
    arr = np.clip(arr + noise, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def apply_jpeg_artifacts(img: Image.Image, rng: random.Random) -> Image.Image:
    from io import BytesIO

    quality = rng.randint(35, 65)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_perspective_skew(img: Image.Image, rng: random.Random) -> Image.Image:
    """Mild photo angle / twist."""
    w, h = img.size
    arr = _pil_to_cv(img)
    dx = rng.randint(8, 22) * rng.choice([-1, 1])
    dy = rng.randint(6, 18) * rng.choice([-1, 1])
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[dx, dy], [w - dx, -dy // 2], [w - dx // 2, h - dy], [-dx // 2, h]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        arr, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE
    )
    return _cv_to_pil(warped)


def apply_ghosting(img: Image.Image, rng: random.Random) -> Image.Image:
    """Bleed-through from reverse side of page."""
    ox, oy = rng.randint(2, 6), rng.randint(2, 6)
    ghost = ImageOps.autocontrast(img.convert("RGB")).point(lambda p: int(p * 0.35))
    base = img.convert("RGB").copy()
    base.paste(ghost, (ox, oy))
    return base


def apply_slight_rotation(img: Image.Image, rng: random.Random) -> Image.Image:
    angle = rng.uniform(-2.5, 2.5)
    return img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(252, 251, 247))


def apply_math_crop_augment(crop: Image.Image, rng: random.Random) -> Tuple[Image.Image, List[str]]:
    """Extra degradation on answer patch only (stronger blur/noise)."""
    tags: List[str] = []
    out = crop
    if rng.random() < 0.35:
        out = apply_blur(out, rng, strength="light")
        tags.append("math_blur")
    if rng.random() < 0.25:
        out = apply_noise(out, rng)
        tags.append("math_noise")
    return out, tags


def pick_paper_style(rng: random.Random, enabled: bool) -> Tuple[str, List[str]]:
    if not enabled:
        return "plain", []
    style = rng.choices(
        ["plain", "lined", "graph"],
        weights=[0.45, 0.35, 0.20],
        k=1,
    )[0]
    tags = [] if style == "plain" else [f"paper_{style}"]
    return style, tags


def apply_capture_augmentations(
    img: Image.Image,
    rng: random.Random,
    enabled: bool = True,
) -> Tuple[Image.Image, List[str]]:
    """
    Apply 1–3 random capture effects to the full worksheet.
    ~10% of samples stay clean when augmentation is enabled.
    """
    if not enabled:
        return img, ["clean"]

    if rng.random() < 0.10:
        return img, ["clean"]

    pool = [
        ("blur", lambda im: apply_blur(im, rng, "medium")),
        ("poor_illumination", lambda im: apply_poor_illumination(im, rng)),
        ("color_cast", lambda im: apply_color_cast(im, rng)),
        ("noise", lambda im: apply_noise(im, rng)),
        ("jpeg", lambda im: apply_jpeg_artifacts(im, rng)),
        ("perspective", lambda im: apply_perspective_skew(im, rng)),
        ("ghosting", lambda im: apply_ghosting(im, rng)),
        ("rotation", lambda im: apply_slight_rotation(im, rng)),
    ]

    n_effects = rng.choices([1, 2, 3], weights=[0.35, 0.45, 0.20], k=1)[0]
    chosen = rng.sample(pool, n_effects)

    out = img.copy()
    tags: List[str] = []
    for name, fn in chosen:
        out = fn(out)
        tags.append(name)

    return out, tags


def tags_to_string(tags: List[str]) -> str:
    return "|".join(tags) if tags else "clean"
