"""Hình cho slide: 6 ô lớn (3x2), chữ đủ to để đọc khi chiếu. Đầu ra INT8 và FP32 là đầu ra chạy THẬT trên Galaxy S25
(artifacts/device_out_*.npy). Không in tên địa điểm."""
import os, sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
d = data.load_all(); te = np.where(d["split"] == "test")[0]
y, r = d["y"][te], d["ratio"][te]
pi8, pf = np.load("artifacts/device_out_int8.npy"), np.load("artifacts/device_out_float.npy")
F = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 29)
T, BAR = 400, 118
rng = np.random.default_rng(4); pick = []
for ratio in (0.0, 0.3, 0.5, 0.7, 0.9, 1.0):
    c = [i for i in np.where(r == ratio)[0] if (y[i] == 1 or ratio == 0)]
    # ô "bình thường": chọn cảnh không có người (xem figures/pred_test_device.jpg, cùng seed 7)
    pick.append(int(np.random.default_rng(7).choice(c)) if ratio == 0 else int(rng.choice(c)))
W = Image.new("RGB", (3 * T, 2 * (T + BAR)), "white"); dr = ImageDraw.Draw(W)
for k, i in enumerate(pick):
    x0, y0 = (k % 3) * T, (k // 3) * (T + BAR)
    W.paste(Image.fromarray(d["X"][te[i]]).resize((T, T), Image.BILINEAR), (x0, y0))
    ok = (pi8[i, 0] > .5) == bool(y[i]); dr.rectangle([x0, y0 + T, x0 + T, y0 + T + BAR], fill=(17, 24, 39))
    lines = [f"thật: {'che %d%%' % round(r[i] * 100) if y[i] else 'bình thường'}",
             f"INT8: p={pi8[i,0]:.2f} → {'CHE' if pi8[i,0] > .5 else 'ok'}, ≈{pi8[i,1]*100:.0f}%",
             f"FP32: p={pf[i,0]:.2f}, ≈{pf[i,1]*100:.0f}%"]
    for j, s in enumerate(lines): dr.text((x0 + 10, y0 + T + 4 + j * 37), s, font=F, fill=(255, 255, 255))
    dr.rectangle([x0, y0, x0 + T - 1, y0 + T + BAR - 1], outline=(34, 197, 94) if ok else (220, 38, 38), width=5)
W.save("figures/pred_slide.jpg", quality=90); print(W.size)
