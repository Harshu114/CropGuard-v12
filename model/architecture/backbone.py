import torch
import torch.nn as nn
import timm

# Strides for the three levels we expose: C3 @ /8, C4 @ /16, C5 @ /32.
# These feed the neck, and their channel counts are read from timm at runtime
# (fasternet_t0 -> [80, 160, 320]).
_LEVEL_INDICES = (1, 2, 3)
_STRIDES = (8, 16, 32)


class Backbone(nn.Module):
    """fasternet_t0 feature pyramid: C3 @ /8 (80ch), C4 @ /16 (160ch), C5 @ /32 (320ch).

    Emits exactly THREE feature maps. This matters: the neck builds one input
    projection per level from `channels`, and the multi-task model unpacks
    `c3, c4, c5 = backbone(x)`. Requesting `out_indices=(0, 1, 2, 3)` (as the
    first version of this file did) yields FOUR maps [40, 80, 160, 320] and the
    unpack raises, while the offline fallback below used `(1, 2, 3)` -> the two
    code paths disagreed on arity. Both now use `_LEVEL_INDICES`.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        try:
            self.net = timm.create_model(
                "fasternet_t0", pretrained=pretrained, features_only=True,
                out_indices=_LEVEL_INDICES,
            )
        except Exception as e:  # HF Hub unreachable (e.g. Kaggle with Internet off)
            if not pretrained:
                raise
            print(f"[Backbone] pretrained download failed ({e}); "
                  "falling back to random init")
            # Same out_indices as the primary path -- only the weights change.
            # Switching to different indices here would change the level count
            # and break the neck with a shape/arity error.
            self.net = timm.create_model(
                "fasternet_t0", pretrained=False, features_only=True,
                out_indices=_LEVEL_INDICES,
            )
        self.channels = self.net.feature_info.channels()  # [80, 160, 320]

    def forward(self, x):
        return self.net(x)  # [C3, C4, C5]
