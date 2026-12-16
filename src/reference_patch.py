"""Chỉ đo vật che dạng 'mảnh dán' với ngân hàng tham chiếu, 2 mức đặc trưng:
 L7  = MobileNetV2 features[:19] (7x7, 1280-d, trường nhìn rất rộng)
 L14 = MobileNetV2 features[:14] (14x14, 96-d, cục bộ hơn)
và 2 nguồn mảnh: cùng camera (ảnh khác, vị trí khác) / camera khác."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference_compare as R
import occluders as oc
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from sklearn.metrics import roc_auc_score
full = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features.to(R.dev).eval()
LEVELS = {"L7": (full, 7), "L14": (full[:14], 14)}

def nb(g): return [[yy * g + xx for yy in range(max(0, y - 1), min(g, y + 2)) for xx in range(max(0, x - 1), min(g, x + 2))] for y in range(g) for x in range(g)]

@torch.no_grad()
def feat(X, m):
    out = []
    for i in range(0, len(X), 64):
        t = torch.from_numpy(np.ascontiguousarray(X[i:i + 64])).to(R.dev).permute(0, 3, 1, 2).float() / 255
        f = m((t - R.M) / R.SD); out.append(torch.nn.functional.normalize(f.flatten(2).transpose(1, 2), dim=-1))
    return torch.cat(out)

def score(q, bank, NB, k):
    sim = torch.einsum("pc,bqc->pbq", q, bank)
    best = torch.stack([sim[p][:, NB[p]].max() for p in range(len(NB))])
    return float(torch.topk(1 - best, k).values.mean())

from PIL import Image
d, rows = R.d, R.rows
def bank_imgs(cam):
    rs = [r for r in R.idx10 if r["cam_id"] == cam]
    return np.stack([np.asarray(Image.open(os.path.join(R.data.ROOT, "data/10min_dataset", r["file"])).convert("RGB").resize((224, 224), Image.BILINEAR)) for r in rs]), [R.ts(r["timestamp"]) for r in rs]

out = {}
for split in ("val", "test"):
    sel = np.where(d["split"] == split)[0]; all_norm = sel[d["y"][sel] == 0]
    sc = {lv: {"normal": [], "patch_same_cam": [], "patch_other_cam": []} for lv in LEVELS}
    rng = np.random.default_rng(5)
    for cam in sorted(set(d["cam"][sel])):
        BX, bt = bank_imgs(cam); ii = sel[d["cam"][sel] == cam]; norm = ii[d["y"][ii] == 0]
        others = all_norm[d["cam"][all_norm] != cam]
        bf = {lv: feat(BX, m) for lv, (m, g) in LEVELS.items()}
        for i in norm:
            t = R.ts(R.src_ts[i]); keep = [j for j, b in enumerate(bt) if abs((b - t).total_seconds()) > 600]
            r_, p_ = float(rng.choice([0.3, 0.5, 0.7, 0.9, 1.0])), str(rng.choice(oc.POSITIONS))
            xs = {"normal": d["X"][i],
                  "patch_same_cam": oc.apply(d["X"][i], r_, p_, "patch", rng, d["X"][rng.choice(norm[norm != i])]),
                  "patch_other_cam": oc.apply(d["X"][i], r_, p_, "patch", rng, d["X"][rng.choice(others)])}
            for lv, (m, g) in LEVELS.items():
                for k, x in xs.items():
                    sc[lv][k].append(score(feat(x[None], m)[0], bf[lv][keep], nb(g), 5 if g == 7 else 20))
    out[split] = {lv: {k: np.array(v) for k, v in s.items()} for lv, s in sc.items()}

res = {}
for lv in LEVELS:
    thr = float(np.quantile(out["val"][lv]["normal"], 0.99)); t = out["test"][lv]
    res[lv] = {"test_false_alarm": float((t["normal"] > thr).mean())}
    for k in ("patch_same_cam", "patch_other_cam"):
        res[lv][k] = {"recall": round(float((t[k] > thr).mean()), 3),
                      "auc": round(float(roc_auc_score(np.r_[np.zeros(len(t["normal"])), np.ones(len(t[k]))], np.r_[t["normal"], t[k]])), 3)}
print(json.dumps(res, indent=1)); json.dump(res, open("results_reference_patch.json", "w"), indent=1)
