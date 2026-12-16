"""Nhánh 2 trên AI Hub: quantize W8A8 (min_max), compile + profile FP32 và INT8 cho Galaxy S25 (SM8750)."""
import json, sys, os, numpy as np, qai_hub as hub
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
d = data.load_all(); rng = np.random.default_rng(0)
tr = np.where(d["split"] == "train")[0]
sel = rng.permutation(np.concatenate([rng.choice(tr[d["y"][tr] == k], 100, replace=False) for k in (0, 1)]))
calib = {"image": [d["X"][i].transpose(2, 0, 1)[None].astype(np.float32) / 255 for i in sel]}
dev = hub.get_devices("Samsung Galaxy S25")[0]
mdl = hub.upload_model("artifacts/refnet.onnx")
spec = {"image": ((1, 3, 224, 224), "float32")}; out = {}
q = hub.submit_quantize_job(mdl, calibration_data=calib, weights_dtype=hub.QuantizeDtype.INT8,
                            activations_dtype=hub.QuantizeDtype.INT8, name="refnet_int8_minmax", options="--range_scheme min_max")
cf = hub.submit_compile_job(mdl, device=dev, name="refnet_float_tflite", input_specs=spec, options="--target_runtime tflite")
print("quantize", q.job_id, "compile_float", cf.job_id, flush=True)
q.wait(); print("quantize status", q.get_status().code, flush=True)
ci = hub.submit_compile_job(q.get_target_model(), device=dev, name="refnet_int8_tflite", input_specs=spec, options="--target_runtime tflite")
cf.wait(); ci.wait(); print("compile", cf.get_status().code, ci.get_status().code, flush=True)
pf = hub.submit_profile_job(cf.get_target_model(), device=dev, name="refnet_float_profile")
pi = hub.submit_profile_job(ci.get_target_model(), device=dev, name="refnet_int8_profile")
pf.wait(); pi.wait()
res = {"quantize": q.job_id, "compile_float": cf.job_id, "compile_int8": ci.job_id, "profile_float": pf.job_id, "profile_int8": pi.job_id}
for tag, p in (("float", pf), ("int8", pi)):
    pr = p.download_profile(); es = pr["execution_summary"]
    from collections import Counter
    res[tag] = {"inference_us": es["estimated_inference_time"], "peak_mem_mb": es["inference_memory_peak_range"][1] / 1e6,
                "compute_units": dict(Counter(x.get("compute_unit") for x in pr["execution_detail"]))}
json.dump(res, open("results_ref_device.json", "w"), indent=1); print(json.dumps(res, indent=1))
