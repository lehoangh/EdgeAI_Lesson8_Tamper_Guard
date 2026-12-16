"""Đo nhánh 2 THẬT trên Galaxy S25: chạy bộ trích đặc trưng INT8 (và FP32) trên 400 ảnh gồm ảnh tham chiếu +
ảnh kiểm tra của 10 camera test, tải đặc trưng về, so khớp bằng cùng thuật toán với app (RefMatcher), chọn ngưỡng cố định."""
import json, os, sys, csv, datetime as dt, numpy as np, qai_hub as hub, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, occluders as oc
from sklearn.metrics import roc_auc_score
THR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.70
d = data.load_all(); rows = data.read_labels(); ts = lambda s: dt.datetime.strptime(s, "%Y%m%d_%H%M%S")
idx10 = list(csv.DictReader(open(os.path.join(data.ROOT, "data/10min_dataset/index.csv"), encoding="utf-8")))
sel = np.where(d["split"] == "test")[0]; all_norm = sel[d["y"][sel] == 0]; rng = np.random.default_rng(11)
imgs, meta = [], []   # meta: (cam, role)
for cam in sorted(set(d["cam"][sel])):
    ii = sel[d["cam"][sel] == cam]; norm = ii[d["y"][ii] == 0]; occ = ii[d["y"][ii] == 1]; others = all_norm[d["cam"][all_norm] != cam]
    q = rng.choice(norm, 6, replace=False); qt = [ts(rows[i]["source_timestamp"]) for i in q]
    for i in q:
        imgs.append(d["X"][i]); meta.append((cam, "normal"))
        r_, p_ = float(rng.choice([0.3, 0.5, 0.7, 0.9, 1.0])), str(rng.choice(oc.POSITIONS))
        imgs.append(oc.apply(d["X"][i], r_, p_, "patch", rng, d["X"][rng.choice(others)])); meta.append((cam, "patch_other_cam"))
        imgs.append(oc.apply(d["X"][i], r_, p_, "patch", rng, d["X"][rng.choice(norm[norm != i])])); meta.append((cam, "patch_same_cam"))
    for i in rng.choice(occ, 6, replace=False): imgs.append(d["X"][i]); meta.append((cam, "dataset_occluded"))
    cand = [r for r in idx10 if r["cam_id"] == cam and all(abs((ts(r["timestamp"]) - t).total_seconds()) > 600 for t in qt)]
    for r in rng.choice(cand, 16, replace=False):
        imgs.append(np.asarray(Image.open(os.path.join(data.ROOT, "data/10min_dataset", r["file"])).convert("RGB").resize((224, 224), Image.BILINEAR))); meta.append((cam, "bank"))
print(len(imgs), "ảnh", flush=True)
jobs = json.load(open("results_ref_device.json")); dev = hub.get_devices("Samsung Galaxy S25")[0]
X = [x.transpose(2, 0, 1)[None].astype(np.float32) / 255 for x in imgs]
out = {"threshold": THR, "n_images": len(imgs)}
for tag, cid in (("int8", jobs["compile_int8"]), ("float", jobs["compile_float"])):
    ij = hub.submit_inference_job(hub.get_job(cid).get_target_model(), device=dev, inputs={"image": X}, name=f"refnet_{tag}_e2e")
    print(tag, ij.job_id, flush=True); ij.wait()
    o = ij.download_output_data(); F = np.concatenate([np.array(a).reshape(1, 96, 196) for a in list(o.values())[0]])
    F = torch.nn.functional.normalize(torch.from_numpy(F).transpose(1, 2), dim=-1)   # N,196,96
    G = 14; NB = [[(yy * G + xx) for yy in range(max(0, y - 1), min(G, y + 2)) for xx in range(max(0, x - 1), min(G, x + 2))] for y in range(G) for x in range(G)]
    def score(qf, bank):
        sim = torch.einsum("pc,bqc->pbq", qf, bank); best = torch.stack([sim[p][:, NB[p]].max() for p in range(196)])
        return float(torch.topk(1 - best, 20).values.mean())
    sc = {}
    for cam in sorted(set(m[0] for m in meta)):
        bank = F[[k for k, m in enumerate(meta) if m == (cam, "bank")]]
        for k, m in enumerate(meta):
            if m[0] == cam and m[1] != "bank": sc.setdefault(m[1], []).append(score(F[k], bank))
    sc = {k: np.array(v) for k, v in sc.items()}; r = {"job": ij.job_id, "false_alarm": float((sc["normal"] > THR).mean()),
                                                     "normal_max": float(sc["normal"].max())}
    for k in ("dataset_occluded", "patch_other_cam", "patch_same_cam"):
        r[k] = {"recall": float((sc[k] > THR).mean()), "median": float(np.median(sc[k])),
                "auc": float(roc_auc_score(np.r_[np.zeros(len(sc["normal"])), np.ones(len(sc[k]))], np.r_[sc["normal"], sc[k]]))}
    out[tag] = r; print(tag, json.dumps(r, indent=1), flush=True)
json.dump(out, open("results_ref_device_e2e.json", "w"), indent=1)
