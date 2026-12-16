"""Tải model QDQ do job quantize của AI Hub tạo ra, in ra đường dẫn model.onnx. Dùng: python src/fetch_qdq.py <job_id>"""
import glob, os, shutil, sys, zipfile, qai_hub as hub
jid = sys.argv[1]; out = f"artifacts/qdq_{jid}"
if not glob.glob(out + "/**/model.onnx", recursive=True):
    shutil.rmtree(out, ignore_errors=True)
    zipfile.ZipFile(hub.get_job(jid).get_target_model().download(out + ".zip")).extractall(out)
print(glob.glob(out + "/**/model.onnx", recursive=True)[0])
