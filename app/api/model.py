import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import math

# Import components from architecture files
from .backbone import Backbone
from .neck import BiFPNLite
from .heads import (
    DecoupledDetHead,
    ClassificationHead,
    LightHamLiteDecoder,
    SeverityHead,
    TaskAdapter
)

class CropGuardMultiTask(nn.Module):
    """
    Upgraded CropGuard Multi-Task Model.
    Incorporates:
    1. Guided Upsampling Module (GUM) via P2 guide features.
    2. Residual Task-Specific Adapters to decouple learning.
    """
    def __init__(self, nc=11, width=96, pretrained=True, reg_max=8):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.width = width

        # 1. Backbone (Now returns [C2, C3, C4, C5])
        self.backbone = Backbone(pretrained)

        # 2. Shared Neck (BiFPN-lite)
        # The backbone.channels is [C2_ch, C3_ch, C4_ch, C5_ch]
        # We pass C3, C4, C5 to the neck as before.
        self.neck = BiFPNLite(channels=self.backbone.channels[1:], width=width)

        # 3. Task-Specific Adapters (Residual Bottlenecks)
        # These allow the model to specialize features for each head
        self.adapters = nn.ModuleDict({
            "det": TaskAdapter(width),
            "cls": TaskAdapter(width),
            "seg": TaskAdapter(width)
        })

        # 4. Multi-Task Heads
        self.det_head = DecoupledDetHead(width, nc, reg_max)
        self.cls_head = ClassificationHead(width, nc)
        self.seg_head = LightHamLiteDecoder(width, guide_ch=self.backbone.channels[0])

        # Projects 1-channel seg logits to a width vector for severity fusion
        self.seg_embed = nn.Sequential(nn.Conv2d(1, width, 1), nn.GELU())
        self.sev_head = SeverityHead(width, width, width)

    def forward(self, x, with_severity=False, active_tasks=None):
        """
        Forward pass with GUM and Task-Adapters.
        """
        # Extract features: [C2, C3, C4, C5]
        feats = self.backbone(x)
        p2, c3, c4, c5 = feats[0], feats[1], feats[2], feats[3]

        # Shared Neck Fusion (only on C3, C4, C5)
        p_shared = self.neck([c3, c4, c5]) # [p3, p4, p5]

        act = active_tasks or {"det", "cls", "seg"}
        out = {}

        # --- Detection Task ---
        if "det" in act:
            # Apply Detection-specific adapter to the pyramid
            p_det = [self.adapters["det"](p) for p in p_shared]
            dets = [self.det_head(p) for p in p_det]
            out["det_cls"] = torch.cat(
                [d[0].flatten(2).transpose(1, 2) for d in dets], dim=1)
            out["det_box"] = torch.cat(
                [d[1].flatten(2).transpose(1, 2) for d in dets], dim=1)

        out["det_sizes"] = [(p_shared[0].shape[-2], p_shared[0].shape[-1]),
                            (p_shared[1].shape[-2], p_shared[1].shape[-1]),
                            (p_shared[2].shape[-2], p_shared[2].shape[-1])]

        # --- Classification Task ---
        if "cls" in act:
            # Apply Classification-specific adapter
            p_cls = [self.adapters["cls"](p) for p in p_shared]
            y_cls, z_c = self.cls_head(p_cls)
            out["cls_logits"], out["z_cls"] = y_cls, z_c

        # --- Segmentation Task (with GUM) ---
        seg_logits = None
        if "seg" in act:
            # Apply Segmentation-specific adapter
            p_seg = [self.adapters["seg"](p) for p in p_shared]
            # Pass p2 (stride 4) as the guide feature for GUM
            seg_logits = self.seg_head(p_seg[0], p_seg[1], p_seg[2], p2, out_size=x.shape[-2:])
            out["seg_logits"] = seg_logits

        # --- Severity Task ---
        if with_severity and seg_logits is not None:
            z_s = self.seg_embed(seg_logits)
            z_s = F.adaptive_avg_pool2d(z_s, 1).flatten(1)
            z_d = F.adaptive_avg_pool2d(p_shared[2], 1).flatten(1) # use p5
            prob = torch.sigmoid(seg_logits)
            ratio = prob.mean(dim=(1, 2, 3))

            # Use the z_c from classification if available, else from shared neck
            z_c_final = out.get("z_cls", F.adaptive_avg_pool2d(p_shared[2], 1).flatten(1))

            sev_cont, sev_ord = self.sev_head(z_s, z_d, z_c_final, ratio)
            out["sev_cont"], out["sev_ord"], out["lesion_ratio"] = sev_cont, sev_ord, ratio

        return out
