"""Nạp dữ liệu, chia theo vị trí (location) và cache ảnh 224x224."""
import csv, os, random
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data", "test_dataset")
CACHE = os.path.join(ROOT, "data", "cache_224.npz")
SIZE = 224


def read_labels():
    with open(os.path.join(DATA, "labels.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_locations(rows, seed=0, n_val=7, n_test=8):
    """Chia theo location: ảnh của cùng một cảnh/camera không xuất hiện ở 2 tập."""
    locs = sorted({r["location"] for r in rows})
    random.Random(seed).shuffle(locs)
    test, val = set(locs[:n_test]), set(locs[n_test:n_test + n_val])
    return {r["file"]: ("test" if r["location"] in test else
                        "val" if r["location"] in val else "train") for r in rows}


def load_all():
    """Trả về dict: X uint8 [N,224,224,3], y, ratio, split, files (cache vào .npz)."""
    rows = read_labels()
    split = split_locations(rows)
    if not os.path.exists(CACHE):
        X = np.zeros((len(rows), SIZE, SIZE, 3), np.uint8)
        for i, r in enumerate(rows):
            im = Image.open(os.path.join(DATA, r["file"])).convert("RGB")
            X[i] = np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR))
        np.savez(CACHE, X=X)
    X = np.load(CACHE)["X"]
    return dict(
        X=X,
        y=np.array([int(r["label"]) for r in rows]),
        ratio=np.array([float(r["cover_ratio"]) for r in rows], np.float32),
        split=np.array([split[r["file"]] for r in rows]),
        cam=np.array([r["cam_id"] for r in rows]),
        loc=np.array([r["location"] for r in rows]),
        files=[r["file"] for r in rows],
    )


def load_extra_normals(split_names=("train",)):
    """Ảnh bình thường (không nhãn) từ 10min_dataset, CHỈ của các location thuộc tập train
    (tránh rò rỉ sang val/test). Trả về uint8 [M,224,224,3]."""
    rows = read_labels()
    sp = split_locations(rows)
    loc_split = {r["location"]: sp[r["file"]] for r in rows}
    cam_loc = {r["cam_id"]: r["location"] for r in rows}
    cache = os.path.join(ROOT, "data", "cache_extra_%s.npy" % "_".join(split_names))
    if os.path.exists(cache):
        return np.load(cache)
    base = os.path.join(ROOT, "data", "10min_dataset")
    out = []
    for cam, loc in sorted(cam_loc.items()):
        if loc_split[loc] not in split_names:
            continue
        for fn in sorted(os.listdir(os.path.join(base, cam))):
            im = Image.open(os.path.join(base, cam, fn)).convert("RGB")
            out.append(np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR)))
    out = np.stack(out); np.save(cache, out)
    return out
