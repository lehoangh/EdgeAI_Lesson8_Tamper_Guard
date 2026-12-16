"""Ẩn danh tên camera/địa điểm trước khi đưa ra ngoài (hình, nhật ký, báo cáo).
Tên thật (location) và cam_id (UUID) được đổi thành site_XX / cam_XX theo thứ tự xáo trộn cố định,
nên mã không tiết lộ thứ tự chữ cái của tên. Bảng đối chiếu nằm ở data/anon_map.json (thư mục data/ không được commit)."""
import json, os, random
import data

MAP = os.path.join(data.ROOT, "data", "anon_map.json")

def _build():
    rows = data.read_labels()
    locs = sorted({r["location"] for r in rows}); cams = sorted({r["cam_id"] for r in rows})
    rnd = random.Random(2026); rnd.shuffle(locs); rnd.shuffle(cams)
    m = {"location": {l: f"site_{i+1:02d}" for i, l in enumerate(locs)}, "cam": {c: f"cam_{i+1:02d}" for i, c in enumerate(cams)}}
    json.dump(m, open(MAP, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return m

def _load():
    return json.load(open(MAP, encoding="utf-8")) if os.path.exists(MAP) else _build()

_M = _load()
def loc(name):   return _M["location"][name]
def cam(cam_id): return _M["cam"][cam_id]
