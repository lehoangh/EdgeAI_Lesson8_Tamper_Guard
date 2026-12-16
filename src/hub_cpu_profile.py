"""Profile cùng file .tflite nhưng ép chạy CPU (và GPU) để so với NPU."""
import json, qai_hub as hub
dev = hub.get_devices("Samsung Galaxy S25")[0]
jf = json.load(open("artifacts/hub_jobs_float.json")); jq = json.load(open("artifacts/hub_jobs_int8.json"))
out = {}
for tag, cid in (("float", jf["compile_float"]), ("int8", jq["compile_int8"])):
    tm = hub.get_job(cid).get_target_model()
    for cu in ("cpu", "gpu"):
        if tag == "int8" and cu == "gpu":
            continue
        p = hub.submit_profile_job(tm, device=dev, name=f"tampernet_{tag}_{cu}", options=f"--compute_unit {cu}")
        out[f"{tag}_{cu}"] = p.job_id
for k, j in out.items():
    job = hub.get_job(j); job.wait()
    es = job.download_profile()["execution_summary"]
    out[k] = {"job": j, "inference_us": es["estimated_inference_time"]}
    print(k, out[k], flush=True)
json.dump(out, open("artifacts/hub_jobs_cpu_gpu.json", "w"), indent=1)
