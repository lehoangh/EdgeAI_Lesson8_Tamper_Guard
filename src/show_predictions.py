"""Vẽ lưới ảnh kèm dự đoán.
(1) figures/pred_test_device.jpg: 400 ảnh test, đầu ra INT8 chạy THẬT trên Galaxy S25 (artifacts/device_out_int8.npy).
(2) figures/pred_stress.jpg: tập stress, so float và INT8 (onnxruntime CPU)."""
import json, subprocess, glob, os, sys, numpy as np, onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, occluders as oc, anon

d = data.load_all(); te = np.where(d["split"] == "test")[0]
y, r, loc = d["y"][te], d["ratio"][te], d["loc"][te]
pi8 = np.load("artifacts/device_out_int8.npy"); pf = np.load("artifacts/device_out_float.npy")
try: F = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 13)
except Exception: F = ImageFont.load_default()
T = 224

def tile(img, lines, ok):
    im = Image.fromarray(img).convert("RGB"); dr = ImageDraw.Draw(im)
    dr.rectangle([0, T - 16 * len(lines) - 4, T, T], fill=(0, 0, 0))
    for k, s in enumerate(lines): dr.text((4, T - 16 * (len(lines) - k) - 2), s, font=F, fill=(255, 255, 255))
    dr.rectangle([0, 0, T - 1, T - 1], outline=(40, 200, 60) if ok else (230, 40, 40), width=4)
    return im

def grid(tiles, cols, path, title):
    rows = (len(tiles) + cols - 1) // cols
    W = Image.new("RGB", (cols * T, rows * T + 26), (255, 255, 255)); ImageDraw.Draw(W).text((6, 5), title, font=F, fill=(0, 0, 0))
    for k, t in enumerate(tiles): W.paste(t, ((k % cols) * T, 26 + (k // cols) * T))
    W.save(path, quality=88); print("saved", path)

# (1) test, đầu ra thiết bị: chọn đều các tỉ lệ che + ảnh bình thường ở nhiều địa điểm, và ảnh "khó nhất" (p gần 0.5 nhất)
rng = np.random.default_rng(7); pick = []
for ratio in (0.0, 0.0, 0.0, 0.3, 0.5, 0.7, 0.9, 1.0):
    c = [i for i in np.where(r == ratio)[0] if i not in pick]; pick.append(int(rng.choice(c)))
pick += [int(i) for i in np.argsort(np.abs(pi8[:, 0] - 0.5))[:4] if i not in pick][:4]
tiles = []
for i in pick:
    p, rr = pi8[i]; pred = p > .5
    tiles.append(tile(d["X"][te[i]], [f"thật: {'CHE %d%%' % (r[i]*100) if y[i] else 'bình thường'}",
                                      f"INT8 NPU: p={p:.2f} -> {'CHE' if pred else 'ok'}, ≈{rr*100:.0f}%",
                                      f"FP32 NPU: p={pf[i,0]:.2f}, ≈{pf[i,1]*100:.0f}%", anon.loc(loc[i])], pred == y[i]))
grid(tiles, 4, "figures/pred_test_device.jpg",
     "Tập test, đầu ra chạy trên Galaxy S25 (SM8750). Hàng 3 = 4 ảnh có p(INT8) gần 0.5 nhất. Viền xanh = đúng, đỏ = sai")

# (2) stress: cùng ảnh bình thường, mỗi loại vật che một ô
S = {"FP32": ort.InferenceSession("artifacts/tampernet.onnx", providers=["CPUExecutionProvider"]),
     "INT8": ort.InferenceSession(subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fetch_qdq.py"), json.load(open("artifacts/hub_jobs_int8.json"))["quantize"]], capture_output=True, text=True, check=True).stdout.split()[-1], providers=["CPUExecutionProvider"])}
run = lambda s, x: s.run(None, {"image": x.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0]
norm = [te[i] for i in np.where(y == 0)[0]]; rng = np.random.default_rng(3); tiles = []
for base in rng.choice(norm, 2, replace=False):
    for kind in ["solid_dark", "noise", "solid_bright", "gradient", "blur", "texture_dark", "patch"]:
        ratio = 0.5; pos = str(rng.choice(oc.POSITIONS))
        x = oc.apply(d["X"][base], ratio, pos, kind, rng, d["X"][rng.choice(norm)])
        a, b = run(S["FP32"], x), run(S["INT8"], x)
        tiles.append(tile(x, [f"{kind}, che 50% ({pos})", f"FP32: p={a[0]:.2f}, ≈{a[1]*100:.0f}%", f"INT8: p={b[0]:.2f}, ≈{b[1]*100:.0f}%"], b[0] > .5))
grid(tiles, 7, "figures/pred_stress.jpg", "Tập stress (vật che nhân tạo, phần lớn chưa thấy khi huấn luyện). Viền = INT8 đúng (xanh) / sai (đỏ)")
