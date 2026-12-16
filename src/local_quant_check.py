"""Kiểm tra nhanh INT8 W8A8 trên CPU bằng onnxruntime trước khi gửi AI Hub."""
import sys, os, numpy as np, onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
d = data.load_all(); rng = np.random.default_rng(0)
tr = np.where(d["split"] == "train")[0]; te = np.where(d["split"] == "test")[0]
sel = np.concatenate([rng.choice(tr[d["y"][tr] == k], 100, replace=False) for k in (0, 1)])
f = lambda i: d["X"][i].transpose(2, 0, 1)[None].astype(np.float32) / 255
class R(CalibrationDataReader):
    def __init__(s): s.it = iter([{"image": f(i)} for i in sel])
    def get_next(s): return next(s.it, None)
src = sys.argv[1] if len(sys.argv) > 1 else "artifacts/tampernet.onnx"
quantize_static(src, "artifacts/_local_int8.onnx", R(), quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
for n in (src, "artifacts/_local_int8.onnx"):
    s = ort.InferenceSession(n, providers=["CPUExecutionProvider"])
    p = np.array([s.run(None, {"image": f(i)})[0][0] for i in te])
    y = d["y"][te]
    print(n, "acc", ((p[:, 0] > .5) == y).mean(), "FA", (p[y == 0, 0] > .5).mean(), "ratio MAE", np.abs(p[:, 1] - d["ratio"][te]).mean().round(3))
