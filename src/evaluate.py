"""So sánh baseline CPU, CNN 'plain' và CNN 'aug' trên: (1) tập test gốc, (2) tập stress:
ảnh bình thường của camera test bị che bằng vật che KHÔNG thấy lúc huấn luyện."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, occluders as oc
from baseline_cpu import feats
from model import TamperNet
from sklearn.linear_model import LogisticRegression

d = data.load_all(); rng = np.random.default_rng(123)
tr, te = d["split"] == "train", d["split"] == "test"
clf = LogisticRegression(C=10, max_iter=5000).fit(np.array([feats(x) for x in d["X"][tr]]), d["y"][tr])
dev = "mps" if torch.backends.mps.is_available() else "cpu"
nets = {}
for n in ("plain", "aug", "aug_extra", "v2", "v3_mnv2"):
    if not os.path.exists(f"artifacts/{n}.pt"):   # các bản thử (ablation) không được commit; chỉ so những bản có sẵn
        print("bỏ qua", n, "(không có artifacts/%s.pt)" % n); continue
    m = TamperNet(False, arch="mnv2" if n == "v3_mnv2" else "mnv3s"); m.load_state_dict(torch.load(f"artifacts/{n}.pt")); nets[n] = m.to(dev).eval()


def run(X):
    out = {"baseline_cpu": clf.predict_proba(np.array([feats(x) for x in X]))[:, 1] > .5}
    for n, m in nets.items():
        with torch.no_grad():
            p = torch.cat([m(torch.from_numpy(X[i:i+100]).permute(0,3,1,2).float().div(255).to(dev)).cpu()
                           for i in range(0, len(X), 100)])
        out[f"cnn_{n}"] = (p[:, 0] > 0).numpy()
    return out


res = {}
Xte, yte = d["X"][te], d["y"][te]
r = run(Xte); res["test_original"] = {k: round(float((v == yte).mean()), 4) for k, v in r.items()}

norm_idx = np.where(te & (d["y"] == 0))[0]
res["stress_recall_per_kind"] = {}; res["stress_false_alarm"] = {}
for kind in oc.SEEN_KINDS + oc.UNSEEN_KINDS:
    Xs = []
    for i in norm_idx:
        Xs.append(oc.apply(d["X"][i], float(rng.choice([0.3, 0.5, 0.7, 0.9, 1.0])), str(rng.choice(oc.POSITIONS)),
                           kind, rng, d["X"][rng.choice(norm_idx)]))
    r = run(np.array(Xs))
    res["stress_recall_per_kind"][kind + (" (unseen)" if kind in oc.UNSEEN_KINDS else " (seen)")] = {
        k: round(float(v.mean()), 3) for k, v in r.items()}
r = run(d["X"][norm_idx]); res["stress_false_alarm"] = {k: round(float(v.mean()), 3) for k, v in r.items()}
print(json.dumps(res, indent=1)); json.dump(res, open("results_eval_float.json", "w"), indent=1)
