"""Baseline luật + logistic regression trên CPU: không dùng NN.
Đặc trưng: tỉ lệ khối phẳng (std thấp) ở nhiều ngưỡng, tỉ lệ khối tối, và
chiều dài lớn nhất của vùng phẳng liên tục theo hàng/cột khối."""
import sys, time, json
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

B = 14  # khối 14x14 trên ảnh 224x224 -> lưới 16x16


def feats(img):
    g = img.astype(np.float32).mean(-1)
    blk = g.reshape(224 // B, B, 224 // B, B).swapaxes(1, 2).reshape(16, 16, -1)
    std, mean = blk.std(-1), blk.mean(-1)
    f = []
    for t in (1.0, 2.0, 4.0):
        flat = std < t
        f.append(flat.mean())
        # cạnh lớn nhất của dải phẳng liên tục theo hàng và cột (che từng phần)
        f.append(flat.mean(1).max())
        f.append(flat.mean(0).max())
    f += [(mean < 30).mean(), (mean < 60).mean(), g.mean() / 255]
    return f


def run():
    d = data.load_all()
    t0 = time.perf_counter()
    F = np.array([feats(x) for x in d["X"]])
    ms = (time.perf_counter() - t0) / len(F) * 1e3
    tr, va, te = (d["split"] == s for s in ("train", "val", "test"))
    clf = LogisticRegression(C=10, max_iter=5000).fit(F[tr], d["y"][tr])
    out = {"ms_per_image_cpu_python": round(ms, 3)}
    for n, m in (("val", va), ("test", te)):
        p = clf.predict_proba(F[m])[:, 1]
        out[n] = dict(acc=accuracy_score(d["y"][m], p > .5), auc=roc_auc_score(d["y"][m], p),
                      cm=confusion_matrix(d["y"][m], p > .5).tolist())
    p = clf.predict_proba(F[te])[:, 1]
    out["test_recall_by_cover"] = {
        str(r): round(float((p[(d["ratio"][te] == r)] > .5).mean()), 3)
        for r in sorted(set(d["ratio"][te])) if r > 0}
    print(json.dumps(out, indent=1))
    json.dump(out, open(data.os.path.join(data.ROOT, "results_baseline_cpu.json"), "w"), indent=1)


if __name__ == "__main__":
    run()
