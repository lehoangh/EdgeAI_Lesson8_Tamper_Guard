"""Nhánh 2: bộ trích đặc trưng cho so sánh với ảnh tham chiếu.
MobileNetV2 (ImageNet) cắt sau features[13] -> [1,96,14,14]. Chuẩn hóa ImageNet nằm trong model.
Chuẩn hóa L2 theo kênh và so cosine làm trên CPU (RefMatcher.java) để model chỉ có Conv/Clip/Add."""
import os, torch, numpy as np, onnx, onnxruntime as ort
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

class Ref(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.f = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features[:14].eval()
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))
    def forward(self, x):
        return self.f((x - self.mean) / self.std)

if __name__ == "__main__":
    m = Ref().eval(); x = torch.rand(1, 3, 224, 224)
    torch.onnx.export(m, x, "artifacts/refnet.onnx", input_names=["image"], output_names=["feat"], opset_version=17, dynamo=False)
    g = onnx.load("artifacts/refnet.onnx"); onnx.checker.check_model(g)
    print("ops", sorted({n.op_type for n in g.graph.node}), "| int64 init:", [i.name for i in g.graph.initializer if i.data_type == 7][:3])
    s = ort.InferenceSession("artifacts/refnet.onnx"); o = s.run(None, {"image": x.numpy()})[0]
    print("out", o.shape, "max diff", np.abs(o - m(x).detach().numpy()).max(), "MB", os.path.getsize("artifacts/refnet.onnx") / 1e6)
