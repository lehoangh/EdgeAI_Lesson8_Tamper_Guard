import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import TamperNet
import onnx, onnxruntime as ort
m = TamperNet(False, arch="mnv2"); m.load_state_dict(torch.load("artifacts/v3_mnv2.pt", map_location="cpu")); m.eval()


class Export(torch.nn.Module):
    """Đầu ra [1,2] = sigmoid(head) = [xác suất bị che, tỉ lệ che], một phép Sigmoid duy nhất.
    Tương đương toán học với TamperNet.forward + sigmoid(logit), nhưng không có Slice/Concat ở cuối:
    lượng tử của AI Hub gán thang 2.5e-7 cho Concat cuối khiến INT8 ra toàn 0 (xem README)."""
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        m = self.m
        return torch.sigmoid(m.head(m.pool(m.features((x - m.mean) / m.std))))


ref = m; m = Export(m).eval()
x = torch.rand(1, 3, 224, 224)
torch.onnx.export(m, x, "artifacts/tampernet.onnx", input_names=["image"], output_names=["out"],
                  opset_version=17, dynamo=False)
g = onnx.load("artifacts/tampernet.onnx")
onnx.checker.check_model(g)
print("input", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.graph.input])
print("ops", sorted({n.op_type for n in g.graph.node}))
print("int64 init:", [i.name for i in g.graph.initializer if i.data_type == 7][:5])
s = ort.InferenceSession("artifacts/tampernet.onnx")
d = np.random.rand(1, 3, 224, 224).astype(np.float32)
ref_out = ref(torch.from_numpy(d)).detach(); ref_out[:, 0] = torch.sigmoid(ref_out[:, 0])
print("max diff vs TamperNet", np.abs(s.run(None, {"image": d})[0] - ref_out.numpy()).max())
print("max diff torch vs onnx", np.abs(s.run(None, {"image": d})[0] - m(torch.from_numpy(d)).detach().numpy()).max())
print("size MB", os.path.getsize("artifacts/tampernet.onnx") / 1e6)
