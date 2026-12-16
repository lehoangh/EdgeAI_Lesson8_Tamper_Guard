import json, qai_hub as hub
dev = hub.get_devices("Samsung Galaxy S25")[0]
print("device:", dev.name)
mdl = hub.upload_model("artifacts/tampernet.onnx")
c = hub.submit_compile_job(mdl, device=dev, name="tampernet_float_tflite",
        input_specs={"image": ((1, 3, 224, 224), "float32")}, options="--target_runtime tflite")
print("compile", c.job_id); c.wait()
print("compile status", c.get_status().code)
p = hub.submit_profile_job(c.get_target_model(), device=dev, name="tampernet_float_profile")
print("profile", p.job_id); p.wait(); print("profile status", p.get_status().code)
json.dump({"device": dev.name, "model_id": mdl.model_id, "compile_float": c.job_id, "profile_float": p.job_id},
          open("artifacts/hub_jobs_float.json", "w"), indent=1)
