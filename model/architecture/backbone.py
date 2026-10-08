import torch
import torch.nn as nn
import timm
class Backbone(nn.Module):
    """fasternet_t0 feature pyramid: C3 @ /8 (80ch), C4 @ /16 (160ch), C5 @ /32 (320ch)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        try:
            self.net = timm.create_model(
                "fasternet_t0", pretrained=pretrained, features_only=True,
                out_indices=(0, 1, 2, 3),
            )
        except Exception as e:  # HF Hub unreachable (Kaggle Internet off)
            if pretrained:
                print(f"[Backbone] pretrained download failed ({e}); "
                      "falling back to random init")
            self.net = timm.create_model(
                "fasternet_t0", pretrained=False, features_only=True,
                out_indices=(1, 2, 3),
            )
        self.channels = self.net.feature_info.channels()  # [80, 160, 320]

    def forward(self, x):
        return self.net(x)  # [C2, C3, C4, C5]

