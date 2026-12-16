"""So float ONNX và INT8 QDQ (AI Hub job jp2298qrp) trên tập stress: ảnh bình thường của địa điểm test
bị che bằng từng loại vật che (giống evaluate.py, cùng seed)."""
import subprocess, glob, json, os, sys, numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, occluders as oc
d = data.load_all(); rng = np.random.default_rng(123)
te = d["split"] == "test"; norm_idx = np.where(te & (d["y"] == 0))[0]
q = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fetch_qdq.py"), json.load(open("artifacts/hub_jobs_int8.json"))["quantize"]], capture_output=True, text=True, check=True).stdout.split()[-1]
S = {"float": ort.InferenceSession("artifacts/tampernet.onnx", providers=["CPUExecutionProvider"]),
     "int8_qdq": ort.InferenceSession(q, providers=["CPUExecutionProvider"])}
run = lambda s, X: np.array([s.run(None, {"image": x.transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0, 0] for x in X]) > .5
res = {"false_alarm_test_normals": {k: float(run(s, d["X"][norm_idx]).mean()) for k, s in S.items()}, "recall": {}}
for kind in oc.SEEN_KINDS + oc.UNSEEN_KINDS:
    X = [oc.apply(d["X"][i], float(rng.choice([0.3, 0.5, 0.7, 0.9, 1.0])), str(rng.choice(oc.POSITIONS)), kind, rng,
                  d["X"][rng.choice(norm_idx)]) for i in norm_idx]
    tag = kind + (" (chưa thấy)" if kind in oc.UNSEEN_KINDS else " (đã thấy)" if kind in ("solid_dark", "noise") else " (không dùng khi train v3)")
    res["recall"][tag] = {k: round(float(run(s, X).mean()), 3) for k, s in S.items()}
print(json.dumps(res, indent=1, ensure_ascii=False)); json.dump(res, open("results_stress_int8.json", "w"), indent=1, ensure_ascii=False)
