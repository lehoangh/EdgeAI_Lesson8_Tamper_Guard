"""Chạy suy luận trên thiết bị (Galaxy S25, SM8750) cho tập test, so float và INT8; lưu số đo."""
import json, sys, os, numpy as np, qai_hub as hub
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
d = data.load_all(); te = np.where(d["split"] == "test")[0]
X = [d["X"][i].transpose(2, 0, 1)[None].astype(np.float32) / 255 for i in te]
y = d["y"][te]; ratio = d["ratio"][te]
dev = hub.get_devices("Samsung Galaxy S25")[0]
jf = json.load(open("artifacts/hub_jobs_float.json")); jq = json.load(open("artifacts/hub_jobs_int8.json"))
out = {"device": dev.name, "jobs": {**jf, **jq}}
for tag, cid, pid in (("float", jf["compile_float"], jf["profile_float"]), ("int8", jq["compile_int8"], jq["profile_int8"])):
    cj = hub.get_job(cid); tm = cj.get_target_model()
    pr = hub.get_job(pid).download_profile(); es = pr["execution_summary"]
    ij = hub.submit_inference_job(tm, device=dev, inputs={"image": X}, name=f"tampernet_{tag}_test400")
    out[f"inference_{tag}"] = ij.job_id; print(tag, "inference job", ij.job_id, flush=True)
    ij.wait()
    o = ij.download_output_data()
    k = list(o.keys())[0]; p = np.concatenate([np.array(a).reshape(1, -1) for a in o[k]])
    pred = p[:, 0] > 0.5
    out[tag] = dict(
        acc=float((pred == y).mean()), false_alarm=float(pred[y == 0].mean()),
        recall_by_cover={str(r): float(pred[(ratio == r)].mean()) for r in sorted(set(ratio)) if r > 0},
        ratio_mae=float(np.abs(p[:, 1] - ratio).mean()),
        inference_us=es["estimated_inference_time"], peak_mem_mb=es["inference_memory_peak_range"][1] / 1e6,
        compute_units=dict(Counter(x.get("compute_unit") for x in pr["execution_detail"])),
        model_mb=round(os.path.getsize(tm.download("artifacts/_tmp_" + tag + ".tflite") and "artifacts/_tmp_" + tag + ".tflite") / 1e6, 3) if False else None)
    np.save(f"artifacts/device_out_{tag}.npy", p)
json.dump(out, open("results_device.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
