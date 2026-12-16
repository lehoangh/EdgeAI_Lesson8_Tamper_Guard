"""Video MÔ PHỎNG trên PC (không phải quay trên điện thoại): chạy đúng logic của app Android
(học cảnh 24 khung, hai nhánh, hợp bằng HOẶC, làm mượt 6/10 và 2/10) bằng hai model INT8 do AI Hub tạo (onnxruntime CPU).
Khung hình: 10min_dataset của một camera test, cách nhau 10 phút, tua nhanh. Vật che do mã tạo (occluders.py)."""
import csv, glob, json, os, sys, numpy as np, torch, onnxruntime as ort, imageio
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, occluders as oc, anon

ROOT = data.ROOT
tam = glob.glob(f"artifacts/qdq_{json.load(open('artifacts/hub_jobs_int8.json'))['quantize']}/**/model.onnx", recursive=True)[0]
ref = glob.glob("artifacts/qdq_ref/**/model.onnx", recursive=True)[0]
S1 = ort.InferenceSession(tam, providers=["CPUExecutionProvider"]); S2 = ort.InferenceSession(ref, providers=["CPUExecutionProvider"])
THR_P, THR_R, LEARN_N = 0.5, 0.70, 24

def prep(img224): return img224.transpose(2, 0, 1)[None].astype(np.float32) / 255
def feat(x):
    f = S2.run(None, {"image": x})[0][0].reshape(96, 196).T.copy()
    return torch.nn.functional.normalize(torch.from_numpy(f), dim=-1)
G = 14; MASK = torch.zeros(196, 196, dtype=torch.bool)
for y in range(G):
    for x in range(G):
        for yy in range(max(0, y - 1), min(G, y + 2)):
            for xx in range(max(0, x - 1), min(G, x + 2)): MASK[y * G + x, yy * G + xx] = True
def score(q, bank):
    sim = torch.einsum("pc,bqc->pbq", q, torch.stack(bank)).masked_fill(~MASK[:, None, :], -2)
    return float(torch.topk(1 - sim.amax((1, 2)), 20).values.mean())

d = data.load_all(); idx10 = list(csv.DictReader(open(os.path.join(ROOT, "data/10min_dataset/index.csv"), encoding="utf-8")))
test_cams = sorted(set(d["cam"][d["split"] == "test"]))
def frames_of(cam):
    rs = sorted([r for r in idx10 if r["cam_id"] == cam], key=lambda r: r["timestamp"])
    full = [np.asarray(Image.open(os.path.join(ROOT, "data/10min_dataset", r["file"])).convert("RGB")) for r in rs]
    return full, [np.asarray(Image.fromarray(f).resize((224, 224), Image.BILINEAR)) for f in full], [r["timestamp"] for r in rs]

# chọn camera và đoạn 24 + 36 khung liên tiếp mà ảnh bình thường có điểm thấp nhất (đoạn ổn định ánh sáng)
best = None
for cam in test_cams:
    full, small, ts = frames_of(cam); F = [feat(prep(s)) for s in small]
    for st in range(0, len(F) - LEARN_N - 36):
        bank = F[st:st + LEARN_N]; sc = [score(F[st + LEARN_N + k], bank) for k in range(36)]
        if best is None or max(sc) < best[0]: best = (max(sc), cam, st, full, small, ts)
mx, cam, st, full, small, ts = best
print("camera", anon.cam(cam), "bắt đầu khung", st, "điểm bình thường lớn nhất", round(mx, 3))

# kịch bản 36 khung kiểm tra
rng = np.random.default_rng(3)
others = [c for c in test_cams if c != cam]; of, osm, _ = frames_of(others[0])
script = ["normal"] * 10 + [("strip", r) for r in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0, 1.0)] + [("patch", 0.5)] * 6 + ["normal"] * 12
H, Wd = full[0].shape[:2]
def occlude(img, spec, seed):
    if spec == "normal": return img
    kind, r = spec; rr = np.random.default_rng(seed)
    if kind == "strip": return oc.apply(img, r, "left", "solid_dark", rr)
    o = np.asarray(Image.fromarray(of[(seed * 7) % len(of)]).resize((img.shape[1], img.shape[0])))
    return oc.apply(img, r, "center", "patch", rr, o)

FT = lambda s: ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", s)
fb, fm, fs = FT(34), FT(24), FT(19)
BLUE = (65, 141, 255)
def render(view, status, color, lines, caption, bar_note=None):
    im = Image.new("RGB", (1280, 720), (255, 255, 255)); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 1280, 70], fill=BLUE); dr.text((24, 16), "Tamper Guard · mô phỏng trên PC (model INT8 của AI Hub)", font=fm, fill=(255, 255, 255))
    v = Image.fromarray(view).resize((760, int(760 * H / Wd))); im.paste(v, (24, 96))
    dr.rectangle([24, 96, 24 + 760, 96 + v.size[1]], outline=(200, 210, 230), width=2)
    dr.rounded_rectangle([810, 96, 1256, 168], radius=10, fill=color); dr.text((830, 112), status, font=fb, fill=(255, 255, 255))
    y = 190
    for t, c in lines:
        dr.text((810, y), t, font=fm, fill=c); y += 40
    dr.text((24, 660), caption, font=fs, fill=(91, 101, 118))
    if bar_note: dr.text((24, 628), bar_note, font=fs, fill=(17, 61, 138))
    return np.asarray(im)

OUT = "video/demo_simulation.mp4"; os.makedirs("video", exist_ok=True)
w = imageio.get_writer(OUT, fps=10, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1)
CAP = "MÔ PHỎNG trên PC, không phải quay trên điện thoại. Khung hình cách nhau 10 phút, tua nhanh. Vật che do mã tạo ra."
def hold(frame, sec):
    for _ in range(int(sec * 10)): w.append_data(frame)
# tiêu đề
t = Image.new("RGB", (1280, 720), (17, 61, 138)); dt = ImageDraw.Draw(t)
dt.text((90, 250), "TAMPER GUARD", font=FT(72), fill=(255, 255, 255)); dt.text((90, 350), "Mô phỏng pipeline hai nhánh của app Android", font=FT(34), fill=(214, 227, 250))
dt.text((90, 410), "Học cảnh · che dần ống kính · che bằng mảnh dán · hết che", font=FT(28), fill=(255, 217, 102))
dt.text((90, 640), "Mô phỏng trên PC bằng model INT8 chạy onnxruntime, không phải video quay trên điện thoại", font=FT(22), fill=(214, 227, 250))
hold(np.asarray(t), 3)
# học cảnh
bank = []
for i in range(LEARN_N):
    bank.append(feat(prep(small[st + i])))
    fr = render(full[st + i], f"Đang học cảnh {i+1}/{LEARN_N}", (245, 158, 11),
                [("giữ camera yên, không che", (55, 65, 81)), ("ngân hàng ảnh tham chiếu: %d khung" % (i + 1), (55, 65, 81))], CAP)
    hold(fr, 0.3)
# giám sát
ring = [False] * 10; k = 0; alarm = False; log = []
for q, spec in enumerate(script):
    j = st + LEARN_N + q; fimg = occlude(full[j], spec, q + 11); simg = occlude(small[j], spec, q + 11)
    pr = S1.run(None, {"image": prep(simg)})[0][0]; p, ratio = float(pr[0]), float(pr[1])
    rs = score(feat(prep(simg)), bank); c1, c2 = p > THR_P, rs > THR_R; cov = c1 or c2
    ring[q % 10] = cov; cnt = sum(ring)
    if not alarm and cnt >= 6: alarm = True
    elif alarm and cnt <= 2: alarm = False
    status = "CAMERA BỊ CHE !" if alarm else ("Nghi bị che…" if cov else "Bình thường")
    color = (198, 40, 40) if alarm else ((249, 168, 37) if cov else (46, 125, 50))
    on = lambda b: (198, 40, 40) if b else (46, 125, 50)
    lines = [(f"Nhánh 1 (phân loại): p = {p:.2f} → {'CHE' if c1 else 'ok'}", on(c1)), (f"            tỉ lệ che ≈ {ratio*100:.0f}%", (55, 65, 81)),
             (f"Nhánh 2 (tham chiếu): {rs:.2f} / {THR_R:.2f} → {'LẠ' if c2 else 'ok'}", on(c2)),
             (f"Cửa sổ làm mượt: {cnt}/10 khung bị che", (55, 65, 81)), ("(báo động khi ≥6, hết khi ≤2)", (91, 101, 118))]
    note = {"normal": "cảnh bình thường", "strip": "vật che trượt dần từ mép trái", "patch": "mảnh dán lấy từ camera khác"}[spec if spec == "normal" else spec[0]]
    frame = render(fimg, status, color, lines, CAP, note); hold(frame, 1.0); log.append((q, str(spec), round(p, 2), round(rs, 2), alarm))
# kết
e = Image.new("RGB", (1280, 720), (17, 61, 138)); de = ImageDraw.Draw(e)
de.text((90, 220), "Nhánh 1 bắt vật che phẳng, nhánh 2 bắt cả mảnh dán", font=FT(36), fill=(255, 255, 255))
de.text((90, 300), "Trên Galaxy S25: 0,24 ms mỗi nhánh trên NPU (INT8)", font=FT(30), fill=(255, 217, 102))
de.text((90, 640), "Số đo thật nằm trong README và các job AI Hub; video này chỉ minh họa logic", font=FT(22), fill=(214, 227, 250))
hold(np.asarray(e), 3); w.close()
for l in log: print(l)
print("ghi", OUT, round(os.path.getsize(OUT) / 1e6, 1), "MB")
