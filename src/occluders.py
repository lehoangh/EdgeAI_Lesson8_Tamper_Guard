"""Tạo vật che nhân tạo. Hình học bắt chước tập dữ liệu: dải sát mép (left/right/top/bottom)
hoặc khối ở giữa (center), phủ tỉ lệ diện tích `ratio`.
SEEN_KINDS dùng khi huấn luyện; UNSEEN_KINDS chỉ dùng để thử độ tổng quát hóa."""
import numpy as np
from PIL import Image, ImageFilter

POSITIONS = ["left", "right", "top", "bottom", "center"]
SEEN_KINDS = ["solid_dark", "noise", "patch"]
UNSEEN_KINDS = ["blur", "gradient", "solid_bright", "texture_dark"]


def region(h, w, ratio, pos):
    if pos == "left":   return 0, h, 0, max(1, int(w * ratio))
    if pos == "right":  return 0, h, w - max(1, int(w * ratio)), w
    if pos == "top":    return 0, max(1, int(h * ratio)), 0, w
    if pos == "bottom": return h - max(1, int(h * ratio)), h, 0, w
    s = np.sqrt(ratio); hh, ww = int(h * s), int(w * s)
    y0, x0 = (h - hh) // 2, (w - ww) // 2
    return y0, y0 + hh, x0, x0 + ww


def apply(img, ratio, pos, kind, rng, other=None):
    """img uint8 HxWx3 -> bản sao đã bị che."""
    out = img.copy(); h, w = img.shape[:2]
    y0, y1, x0, x1 = region(h, w, ratio, pos)
    hh, ww = y1 - y0, x1 - x0
    if kind == "solid_dark":
        v = int(rng.choice([0, 0, rng.integers(5, 75)]))
        out[y0:y1, x0:x1] = v
    elif kind == "solid_bright":
        out[y0:y1, x0:x1] = rng.integers(150, 256, size=3)
    elif kind == "noise":
        base = rng.integers(0, 200)
        out[y0:y1, x0:x1] = np.clip(base + rng.normal(0, rng.uniform(5, 60), (hh, ww, 3)), 0, 255)
    elif kind == "texture_dark":
        n = rng.normal(0, 25, (hh // 4 + 1, ww // 4 + 1, 1))
        n = np.asarray(Image.fromarray(np.clip(n + 128, 0, 255).astype(np.uint8).repeat(3, 2))
                       .resize((ww, hh), Image.BILINEAR)).astype(np.float32) - 128
        out[y0:y1, x0:x1] = np.clip(35 + n, 0, 255)
    elif kind == "gradient":
        a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        t = np.linspace(0, 1, ww)[None, :, None]
        out[y0:y1, x0:x1] = (a * (1 - t) + b * t).astype(np.uint8)
    elif kind == "blur":
        crop = Image.fromarray(img[y0:y1, x0:x1]).filter(ImageFilter.GaussianBlur(25))
        out[y0:y1, x0:x1] = np.asarray(crop)
    elif kind == "patch":
        src = other if other is not None else img
        sy, sx = int(rng.integers(0, max(1, h - hh))), int(rng.integers(0, max(1, w - ww)))
        out[y0:y1, x0:x1] = src[sy:sy + hh, sx:sx + ww]
    else:
        raise ValueError(kind)
    return out
