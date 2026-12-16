"""Tải model QDQ do job quantize của AI Hub tạo ra, chạy bằng onnxruntime CPU trên tập test.
Kiểm tra nhanh (vài giây) trước khi tốn thời gian compile/inference trên thiết bị."""
import glob, shutil, sys, os, zipfile, numpy as np, onnx, onnx.numpy_helper as nh, onnxruntime as ort, qai_hub as hub
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
jid = sys.argv[1]; out = f"artifacts/qdq_{jid}"
shutil.rmtree(out, ignore_errors=True)
zipfile.ZipFile(hub.get_job(jid).get_target_model().download(out + ".zip")).extractall(out)
f = glob.glob(out + "/**/model.onnx", recursive=True)[0]
g = onnx.load(f); init = {i.name: i for i in g.graph.initializer}
for n in [n for n in g.graph.node if n.op_type == "QuantizeLinear"][-2:]:
    s, z = nh.to_array(init[n.input[1]]), nh.to_array(init[n.input[2]])
    print(f"{n.input[0]}: scale {float(s):.5f} zp {int(z)} -> [{float(s)*(0-int(z)):.2f}, {float(s)*(255-int(z)):.2f}]")
d = data.load_all(); te = np.where(d["split"] == "test")[0]; y = d["y"][te]
sess = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
p = np.array([sess.run(None, {"image": d["X"][i].transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0] for i in te])
print("QDQ trên CPU: acc %.4f  false alarm %.3f  ratio MAE %.3f" % (((p[:, 0] > .5) == y).mean(), (p[y == 0, 0] > .5).mean(),
      np.abs(p[:, 1] - d["ratio"][te]).mean()))
