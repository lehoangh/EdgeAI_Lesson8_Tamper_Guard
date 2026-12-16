"""Làm sạch output của notebook đã chạy trước khi commit:
- bỏ mã màu ANSI; gộp dòng tiến trình (\\r) chỉ giữ trạng thái cuối; bỏ thanh tải/upload và dòng ⏳ của AI Hub
- thay đường dẫn cá nhân bằng <project>; đổi tên địa điểm/camera (nếu lọt vào) sang site_XX/cam_XX
Dùng: python src/clean_notebook.py executed.ipynb capstone_tamper_executed.ipynb"""
import os, re, sys, nbformat as nbf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anon

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
NOISE = re.compile(r"(Uploading dataset|tmp\w+\.h5|\.tflite:|\.onnx:|Downloading|it/s\]|B/s\]|\d+%\|)|⏳|Waiting for .* completion|Type Ctrl\+C")
USER = re.compile(r"/Users/[^/\s]+/[^\s'\"]*?(Lesson_8_Capstone_Project|nb_run\d*)")

def clean(t):
    t = ANSI.sub("", t).replace("\r\n", "\n")          # CRLF -> LF, rồi mới xử lý \r của thanh tiến trình
    lines = []
    for ln in t.split("\n"):
        ln = ln.split("\r")[-1] if "\r" in ln else ln        # thanh tiến trình: giữ trạng thái cuối
        if NOISE.search(ln) and not ln.strip().startswith(("compile", "quantize", "profile")): continue
        lines.append(ln.rstrip())
    t = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    t = USER.sub("<project>", t)
    t = re.sub(r"/Users/[^/\s]+", "<home>", t)
    for name, code in anon._M["location"].items(): t = t.replace(name, code)
    for uid, code in anon._M["cam"].items(): t = t.replace(uid, code).replace(uid[:8], code)
    return t

nb = nbf.read(sys.argv[1], 4)
for c in nb.cells:
    if c.cell_type != "code": continue
    c.metadata.pop("execution", None)
    for o in c.outputs:
        if o.output_type == "stream": o["text"] = clean(o["text"])
        if o.output_type == "error": o["traceback"] = [clean(x) for x in o["traceback"]]
    c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and not o["text"].strip())]
nb.metadata.pop("widgets", None)
nbf.validate(nb); nbf.write(nb, sys.argv[2]); print("ghi", sys.argv[2], round(os.path.getsize(sys.argv[2]) / 1e3), "KB")
