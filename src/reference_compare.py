"""Thử nghiệm: phát hiện che bằng cách so với ảnh tham chiếu của chính camera (ngân hàng từ 10min_dataset).
Đặc trưng: lưới 7x7 vector 1280-d của MobileNetV2 (ImageNet). Với mỗi ô, khoảng cách = 1 - max cosine với
cùng ô (và 8 ô lân cận) của các ảnh tham chiếu. Điểm = trung bình 5 ô xa nhất -> bắt được che cục bộ 30%.
Ngân hàng loại bỏ ảnh cùng thời điểm ±10 phút với ảnh đang kiểm tra (không gian lận)."""
import csv, json, os, sys, datetime as dt, numpy as np, torch
from PIL import Image
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, occluders as oc, anon
from sklearn.metrics import roc_auc_score

dev = "mps" if torch.backends.mps.is_available() else "cpu"
net = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features.to(dev).eval()
M = torch.tensor((0.485, 0.456, 0.406), device=dev).view(1, 3, 1, 1); SD = torch.tensor((0.229, 0.224, 0.225), device=dev).view(1, 3, 1, 1)

@torch.no_grad()
def feat(X):  # uint8 NHWC -> [N,49,1280] chuẩn hóa L2
    out = []
    for i in range(0, len(X), 64):
        t = torch.from_numpy(np.ascontiguousarray(X[i:i + 64])).to(dev).permute(0, 3, 1, 2).float() / 255
        f = net((t - M) / SD)                                   # N,1280,7,7
        out.append(torch.nn.functional.normalize(f.flatten(2).transpose(1, 2), dim=-1).cpu())
    return torch.cat(out)

# lân cận 3x3 trên lưới 7x7
NB = [[(yy * 7 + xx) for yy in range(max(0, y - 1), min(7, y + 2)) for xx in range(max(0, x - 1), min(7, x + 2))]
      for y in range(7) for x in range(7)]

def score(q, bank):  # q [49,C], bank [B,49,C]
    sim = torch.einsum("pc,bqc->pbq", q, bank)                  # 49,B,49
    best = torch.stack([sim[p][:, NB[p]].max() for p in range(49)])
    return float(torch.topk(1 - best, 5).values.mean())

ts = lambda s: dt.datetime.strptime(s, "%Y%m%d_%H%M%S")
d = data.load_all(); rows = data.read_labels(); rng = np.random.default_rng(123)
idx10 = list(csv.DictReader(open(os.path.join(data.ROOT, "data/10min_dataset/index.csv"), encoding="utf-8")))
src_ts = np.array([r["source_timestamp"] for r in rows])

def bank_for(cam):
    rs = [r for r in idx10 if r["cam_id"] == cam]
    X = np.stack([np.asarray(Image.open(os.path.join(data.ROOT, "data/10min_dataset", r["file"])).convert("RGB").resize((224, 224), Image.BILINEAR)) for r in rs])
    return feat(X), [ts(r["timestamp"]) for r in rs]

def run(split):
    sel = np.where(d["split"] == split)[0]
    res = {"normal": []}; kinds = ["dataset_occluded"] + oc.SEEN_KINDS + oc.UNSEEN_KINDS
    for k in kinds: res[k] = []
    for cam in sorted(set(d["cam"][sel])):
        bf, bt = bank_for(cam)
        ii = sel[d["cam"][sel] == cam]
        norm = ii[d["y"][ii] == 0]
        def sc(x, t):
            keep = [j for j, b in enumerate(bt) if abs((b - t).total_seconds()) > 600]
            return score(feat(x[None])[0], bf[keep])
        for i in ii:
            t = ts(src_ts[i]); res["dataset_occluded" if d["y"][i] else "normal"].append(sc(d["X"][i], t))
        for i in norm:
            t = ts(src_ts[i])
            for k in oc.SEEN_KINDS + oc.UNSEEN_KINDS:
                x = oc.apply(d["X"][i], float(rng.choice([0.3, 0.5, 0.7, 0.9, 1.0])), str(rng.choice(oc.POSITIONS)), k, rng,
                             d["X"][rng.choice(norm)])     # patch: lấy từ ảnh khác CÙNG camera (khó nhất)
                res[k].append(sc(x, t))
        print(split, anon.cam(cam), "xong", flush=True)
    return {k: np.array(v) for k, v in res.items()}

val, test = run("val"), run("test")
thr = float(np.quantile(val["normal"], 0.99))   # ngưỡng chọn trên val: 1% báo nhầm
out = {"threshold_from_val_p99": thr, "test_false_alarm": float((test["normal"] > thr).mean())}
for k in test:
    if k == "normal": continue
    out[k] = {"recall": round(float((test[k] > thr).mean()), 3),
              "auc": round(float(roc_auc_score(np.r_[np.zeros(len(test["normal"])), np.ones(len(test[k]))], np.r_[test["normal"], test[k]])), 3)}
print(json.dumps(out, indent=1)); json.dump(out, open("results_reference_compare.json", "w"), indent=1)
np.savez("artifacts/reference_scores.npz", **{f"val_{k}": v for k, v in val.items()}, **{f"test_{k}": v for k, v in test.items()})
