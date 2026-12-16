import json, sys, os, numpy as np, qai_hub as hub
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
d = data.load_all(); rng = np.random.default_rng(0)
tr = np.where(d["split"] == "train")[0]
sel = np.concatenate([rng.choice(tr[d["y"][tr] == k], 100, replace=False) for k in (0, 1)])
# Xáo trộn: nếu để 100 ảnh bình thường đứng trước, AI Hub hiệu chuẩn lớp cuối như chỉ thấy logit âm
# và INT8 luôn ra "không che" (lần chạy j5mj6jdw5). Xen kẽ 2 lớp để khoảng hiệu chuẩn đúng.
sel = rng.permutation(sel)
calib = {"image": [d["X"][i].transpose(2, 0, 1)[None].astype(np.float32) / 255 for i in sel]}
dev = hub.get_devices("Samsung Galaxy S25")[0]
mdl = hub.upload_model("artifacts/tampernet.onnx")
q = hub.submit_quantize_job(mdl, calibration_data=calib, weights_dtype=hub.QuantizeDtype.INT8,
                            activations_dtype=hub.QuantizeDtype.INT8, name="tampernet_int8_w8a8_minmax",
                            # mặc định 8-bit là mse_minimizer: cắt mất đỉnh logit dương ở lớp cuối -> INT8 luôn ra "không che"
                            options="--range_scheme min_max")
print("quantize", q.job_id); q.wait(); print("quantize status", q.get_status().code)
c = hub.submit_compile_job(q.get_target_model(), device=dev, name="tampernet_int8_tflite",
        input_specs={"image": ((1, 3, 224, 224), "float32")}, options="--target_runtime tflite")
print("compile", c.job_id); c.wait(); print("compile status", c.get_status().code)
p = hub.submit_profile_job(c.get_target_model(), device=dev, name="tampernet_int8_profile")
print("profile", p.job_id); p.wait(); print("profile status", p.get_status().code)
json.dump({"quantize": q.job_id, "compile_int8": c.job_id, "profile_int8": p.job_id},
          open("artifacts/hub_jobs_int8.json", "w"), indent=1)
