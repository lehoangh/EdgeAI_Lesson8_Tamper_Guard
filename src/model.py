import torch, torch.nn as nn
from torchvision.models import (mobilenet_v3_small, MobileNet_V3_Small_Weights,
                                mobilenet_v2, MobileNet_V2_Weights)

MEAN = (0.485, 0.456, 0.406); STD = (0.229, 0.224, 0.225)


class TamperNet(nn.Module):
    """Vào: RGB float [0,1], NCHW 1x3x224x224 (chuẩn hóa nằm trong model).
    Ra: [logit_bi_che, ti_le_che(0..1)]."""
    def __init__(self, pretrained=True, arch="mnv3s"):
        super().__init__()
        if arch == "mnv3s":  # Hardswish + SE: INT8 PTQ của AI Hub bị sập (xem README)
            m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
            self.features, self.pool = m.features, m.avgpool
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(576, 128), nn.Hardswish(), nn.Dropout(0.2), nn.Linear(128, 2))
        else:  # mnv2: chỉ ReLU6, thân thiện lượng tử
            m = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained else None)
            self.features, self.pool = m.features, nn.AdaptiveAvgPool2d(1)
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(1280, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        z = self.head(self.pool(self.features((x - self.mean) / self.std)))
        return torch.cat([z[:, :1], torch.sigmoid(z[:, 1:])], 1)
