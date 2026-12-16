"""Đánh giá nhánh 2 (so với ảnh tham chiếu) bằng một model ONNX bất kỳ (float hoặc QDQ INT8 của AI Hub).
Dùng: python src/ref_eval.py <model.onnx> <tên>   -> results_ref_<tên>.json
Hai kiểu ngân hàng:
 all  = toàn bộ ảnh của camera trong 10min_dataset, bỏ ±10 phút quanh ảnh đang kiểm tra
 near = chỉ ảnh cách ảnh đang kiểm tra 10..150 phút (giống app học cảnh trong thời gian ngắn)"""
import csv, json, os, sys, datetime as dt, numpy as np, torch, onnxruntime as ort
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, occluders as oc, anon
from sklearn.metrics import roc_auc_score
path, name = sys.argv[1], sys.argv[2]
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name
dev = "mps" if torch.backends.mps.is_available() else "cpu"

def feats(X):
    out = []
    for x in X:
        f = sess.run(None, {inp: x.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0]      # 96,14,14
        out.append(torch.nn.functional.normalize(torch.from_numpy(f.reshape(96, 196).T.copy()), dim=-1))
    return torch.stack(out)

G = 14
MASK = torch.zeros(196, 196, dtype=torch.bool)
for y in range(G):
    for x in range(G):
        for yy in range(max(0, y - 1), min(G, y + 2)):
            for xx in range(max(0, x - 1), min(G, x + 2)): MASK[y * G + x, yy * G + xx] = True
MASK = MASK.to(dev)

def score(q, bank, k=20):  # q [196,96], bank [B,196,96]
    sim = torch.einsum("pc,bqc->pbq", q.to(dev), bank.to(dev)).masked_fill(~MASK[:, None, :], -2)
    return float(torch.topk(1 - sim.amax((1, 2)), k).values.mean())

ts = lambda s: dt.datetime.strptime(s, "%Y%m%d_%H%M%S")
d = data.load_all(); rows = data.read_labels(); src_ts = np.array([r["source_timestamp"] for r in rows])
idx10 = list(csv.DictReader(open(os.path.join(data.ROOT, "data/10min_dataset/index.csv"), encoding="utf-8")))
cache = f"artifacts/ref_bank_{name}.npz"
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); BANK = {c: torch.from_numpy(z[c]) for c in z.files}
else:
    BANK = {}
    for cam in sorted({r["cam_id"] for r in idx10}):
        rs = [r for r in idx10 if r["cam_id"] == cam]
        X = [np.asarray(Image.open(os.path.join(data.ROOT, "data/10min_dataset", r["file"])).convert("RGB").resize((224, 224), Image.BILINEAR)) for r in rs]
        BANK[cam] = feats(X); print("bank", anon.cam(cam), flush=True)
    np.savez(cache, **{c: v.numpy() for c, v in BANK.items()})
BT = {}
for r in idx10: BT.setdefault(r["cam_id"], []).append(ts(r["timestamp"]))

def pick(cam, t, mode):
    dts = np.array([abs((b - t).total_seconds()) / 60 for b in BT[cam]])
    m = dts > 10 if mode == "all" else (dts >= 10) & (dts <= 150)
    return BANK[cam][torch.from_numpy(np.where(m)[0])]

KINDS = ["dataset_occluded", "solid_dark", "noise", "blur", "gradient", "texture_dark", "patch_same_cam", "patch_other_cam"]
def collect(split, mode):
    sel = np.where(d["split"] == split)[0]; all_norm = sel[d["y"][sel] == 0]
    rng = np.random.default_rng(5); sc = {"normal": []} | {k: [] for k in KINDS}
    for cam in sorted(set(d["cam"][sel])):
        ii = sel[d["cam"][sel] == cam]; norm = ii[d["y"][ii] == 0]; others = all_norm[d["cam"][all_norm] != cam]
        for i in ii:
            t = ts(src_ts[i]); bank = pick(cam, t, mode)
            if d["y"][i]: sc["dataset_occluded"].append(score(feats([d["X"][i]])[0], bank)); continue
            sc["normal"].append(score(feats([d["X"][i]])[0], bank))
            for k in KINDS[1:]:
                r_, p_ = float(rng.choice([0.3, 0.5, 0.7, 0.9, 1.0])), str(rng.choice(oc.POSITIONS))
                if k == "patch_same_cam": x = oc.apply(d["X"][i], r_, p_, "patch", rng, d["X"][rng.choice(norm[norm != i])])
                elif k == "patch_other_cam": x = oc.apply(d["X"][i], r_, p_, "patch", rng, d["X"][rng.choice(others)])
                else: x = oc.apply(d["X"][i], r_, p_, k, rng)
                sc[k].append(score(feats([x])[0], bank))
    return {k: np.array(v) for k, v in sc.items()}

res = {"model": path}
for mode in ("all", "near"):
    v, t = collect("val", mode), collect("test", mode)
    thr = float(np.quantile(v["normal"], 0.99))
    r = {"threshold": round(thr, 4), "val_normal_max": round(float(v["normal"].max()), 4),
         "test_false_alarm": float((t["normal"] > thr).mean()), "test_normal_max": round(float(t["normal"].max()), 4)}
    for k in KINDS:
        r[k] = {"recall": round(float((t[k] > thr).mean()), 3),
                "auc": round(float(roc_auc_score(np.r_[np.zeros(len(t["normal"])), np.ones(len(t[k]))], np.r_[t["normal"], t[k]])), 3),
                "median": round(float(np.median(t[k])), 3)}
    r["test_normal_median"] = round(float(np.median(t["normal"])), 3)
    res[mode] = r; print(mode, json.dumps(r, indent=1), flush=True)
json.dump(res, open(f"results_ref_{name}.json", "w"), indent=1)
