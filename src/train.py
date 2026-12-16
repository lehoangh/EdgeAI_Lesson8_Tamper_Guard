"""Huấn luyện TamperNet. Dùng: python src/train.py --name plain|aug [--aug]"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, occluders as oc
from model import TamperNet

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--aug", action="store_true")
ap.add_argument("--extra", action="store_true", help="thêm ảnh bình thường từ 10min_dataset (chỉ location train)")
ap.add_argument("--kinds", default=",".join(oc.SEEN_KINDS))
ap.add_argument("--p_syn", type=float, default=0.5)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--arch", default="mnv3s")
ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
d = data.load_all()
if a.extra:
    ex = data.load_extra_normals()
    n0 = len(d["X"])
    d["X"] = np.concatenate([d["X"], ex])
    d["y"] = np.concatenate([d["y"], np.zeros(len(ex), int)])
    d["ratio"] = np.concatenate([d["ratio"], np.zeros(len(ex), np.float32)])
    d["split"] = np.concatenate([d["split"], np.array(["train"] * len(ex))])
tr = np.where(d["split"] == "train")[0]
normals_tr = tr[d["y"][tr] == 0]


def to_t(X):  # uint8 NHWC -> float NCHW [0,1]
    return torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255)


def make_batch(idx):
    X = d["X"][idx].copy(); y = d["y"][idx].astype(np.float32); r = d["ratio"][idx].copy()
    if a.aug:  # biến một nửa ảnh bình thường thành ảnh bị che bằng vật che tổng hợp (loại đã thấy)
        for k in range(len(idx)):
            if y[k] == 0 and rng.random() < a.p_syn:
                ratio = float(rng.choice([0.3, 0.5, 0.7, 0.9, 1.0]))
                other = d["X"][rng.choice(normals_tr)]
                X[k] = oc.apply(X[k], ratio, str(rng.choice(oc.POSITIONS)), str(rng.choice(a.kinds.split(","))), rng, other)
                y[k], r[k] = 1, ratio
    flip = rng.random(len(idx)) < 0.5
    X[flip] = X[flip][:, :, ::-1]
    t = to_t(np.ascontiguousarray(X))
    t = t * torch.empty(len(idx), 1, 1, 1).uniform_(0.7, 1.3)  # đổi sáng nhẹ
    return t.clamp(0, 1), torch.from_numpy(y), torch.from_numpy(r)


@torch.no_grad()
def predict(model, X, bs=100):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        out.append(model(to_t(X[i:i + bs]).to(dev)).cpu())
    return torch.cat(out).numpy()


model = TamperNet(arch=a.arch).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
steps = a.epochs * (len(tr) // 32); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
va = np.where(d["split"] == "val")[0]
best, t0 = 0, time.time()
for ep in range(a.epochs):
    model.train(); perm = rng.permutation(tr)
    for i in range(0, len(perm) - 31, 32):
        x, y, r = make_batch(perm[i:i + 32]); x, y, r = x.to(dev), y.to(dev), r.to(dev)
        o = model(x)
        loss = F.binary_cross_entropy_with_logits(o[:, 0], y) + 2.0 * F.mse_loss(o[:, 1], r)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    p = predict(model, d["X"][va]); acc = ((p[:, 0] > 0) == d["y"][va]).mean()
    print(f"ep{ep} loss {loss.item():.3f} val_acc {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if acc >= best:
        best = acc; torch.save(model.state_dict(), f"artifacts/{a.name}.pt")
print("best val acc", best)
