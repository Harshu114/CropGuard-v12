"""
model.py
========
Self-contained CropGuard serving & training architecture patched to integrate
VascuDiffNeck as a drop-in neck option alongside BiFPNLite.

Preserves all canonical CropGuard classes, constructor signatures, and forward
output dictionary keys:
  - Backbone (fasternet_t0, C3=80, C4=160, C5=320)
  - BiFPNLite (default neck when neck=None)
  - VascuDiffNeck (optional PDE neck via neck=VascuDiffNeck(...) or neck="vascudiff")
  - DecoupledDetHead (width=96, nc=11, reg_max=8)
  - ClassificationHead (width=96, nc=11, n_levels=3)
  - LightHamLiteDecoder (width=96 -> full-resolution (B, 1, H, W) mask)
  - SeverityHead (z_seg=96, z_det=96, z_cls=96, k_ord=4)
  - CropGuardMultiTask (nc=11, width=96, pretrained=True, reg_max=8, imagenet_norm=False, neck=None)
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except Exception:
    timm = None

try:
    from vascudiff_neck import VascuDiffNeck
except ImportError:
    try:
        from .vascudiff_neck import VascuDiffNeck  # type: ignore
    except ImportError:
        VascuDiffNeck = None  # type: ignore


_LEVEL_INDICES: Tuple[int, int, int] = (1, 2, 3)
_STRIDES: Tuple[int, int, int] = (8, 16, 32)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
INPUT_NORM_RAW: str = "raw01"
INPUT_NORM_IMAGENET: str = "imagenet"


class _PartialConvBlock(nn.Module):
    """Fallback FasterNet PConv block used only when timm is unavailable."""

    def __init__(self, dim: int, n_div: int = 4) -> None:
        super().__init__()
        self.dim_conv3 = dim // n_div
        self.dim_untouched = dim - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(
            self.dim_conv3,
            self.dim_conv3,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
        )
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
        out = torch.cat([x1, x2], dim=1)
        return x + self.norm(self.mlp(out))


class Backbone(nn.Module):
    """
    Canonical CropGuard FasterNet-T0 Backbone extracting multi-scale features:
      - C3: (B, 80, H/8, W/8)    stride 8
      - C4: (B, 160, H/16, W/16) stride 16
      - C5: (B, 320, H/32, W/32) stride 32
    """

    def __init__(
        self,
        pretrained: bool = True,
        levels: Tuple[int, int, int] = _LEVEL_INDICES,
        allow_random: bool = False,
        imagenet_norm: bool = False,
    ) -> None:
        super().__init__()
        self.levels = tuple(levels)
        self.imagenet_norm = bool(imagenet_norm)
        self.input_norm = INPUT_NORM_IMAGENET if imagenet_norm else INPUT_NORM_RAW

        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("_imagenet_mean", mean, persistent=False)
        self.register_buffer("_imagenet_std", std, persistent=False)

        self.encoder: Optional[nn.Module] = None
        if timm is not None:
            for name in ("fasternet_t0.in1k", "fasternet_t0"):
                try:
                    self.encoder = timm.create_model(
                        name,
                        pretrained=pretrained,
                        features_only=True,
                        out_indices=self.levels,
                    )
                    break
                except Exception:
                    if pretrained and allow_random:
                        try:
                            self.encoder = timm.create_model(
                                name,
                                pretrained=False,
                                features_only=True,
                                out_indices=self.levels,
                            )
                            break
                        except Exception:
                            self.encoder = None
                    else:
                        self.encoder = None

        if self.encoder is not None and hasattr(self.encoder, "feature_info"):
            self.channels: List[int] = list(self.encoder.feature_info.channels())
        else:
            self.channels = [80, 160, 320]
            self.stem = nn.Sequential(
                nn.Conv2d(3, 40, kernel_size=4, stride=4, padding=0, bias=False),
                nn.BatchNorm2d(40),
                nn.SiLU(inplace=True),
                _PartialConvBlock(40),
            )
            self.stage_c3 = nn.Sequential(
                nn.Conv2d(40, 80, kernel_size=2, stride=2, bias=False),
                nn.BatchNorm2d(80),
                _PartialConvBlock(80),
                _PartialConvBlock(80),
            )
            self.stage_c4 = nn.Sequential(
                nn.Conv2d(80, 160, kernel_size=2, stride=2, bias=False),
                nn.BatchNorm2d(160),
                _PartialConvBlock(160),
                _PartialConvBlock(160),
            )
            self.stage_c5 = nn.Sequential(
                nn.Conv2d(160, 320, kernel_size=2, stride=2, bias=False),
                nn.BatchNorm2d(320),
                _PartialConvBlock(320),
                _PartialConvBlock(320),
            )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        if self.imagenet_norm:
            x = (x - self._imagenet_mean) / self._imagenet_std
        if self.encoder is not None:
            feats = self.encoder(x)
            return [feats[0], feats[1], feats[2]]
        s1 = self.stem(x)
        c3 = self.stage_c3(s1)
        c4 = self.stage_c4(c3)
        c5 = self.stage_c5(c4)
        return [c3, c4, c5]


class _DWConvBlock(nn.Module):
    """Depthwise separable 3x3 convolution block used in BiFPNLite and heads."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                width, width, kernel_size=3, padding=1, groups=width, bias=False
            ),
            nn.Conv2d(width, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BiFPNLite(nn.Module):
    """
    Canonical CropGuard BiFPNLite Neck.
    Takes [C3, C4, C5] (80, 160, 320) -> returns [P3, P4, P5] (each width=96).
    """

    def __init__(
        self, channels: Sequence[int] = (80, 160, 320), width: int = 96
    ) -> None:
        super().__init__()
        c3, c4, c5 = channels
        self.p3_lat = nn.Sequential(
            nn.Conv2d(c3, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )
        self.p4_lat = nn.Sequential(
            nn.Conv2d(c4, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )
        self.p5_lat = nn.Sequential(
            nn.Conv2d(c5, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )

        self.td_p4 = _DWConvBlock(width)
        self.td_p3 = _DWConvBlock(width)
        self.bu_p4 = _DWConvBlock(width)
        self.bu_p5 = _DWConvBlock(width)

        self.down_p3 = nn.Conv2d(
            width, width, kernel_size=3, stride=2, padding=1, groups=width, bias=False
        )
        self.down_p4 = nn.Conv2d(
            width, width, kernel_size=3, stride=2, padding=1, groups=width, bias=False
        )

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        c3, c4, c5 = feats
        p3_in = self.p3_lat(c3)
        p4_in = self.p4_lat(c4)
        p5_in = self.p5_lat(c5)

        p5_up = F.interpolate(p5_in, size=p4_in.shape[-2:], mode="nearest")
        p4_td = self.td_p4(p4_in + p5_up)

        p4_up = F.interpolate(p4_td, size=p3_in.shape[-2:], mode="nearest")
        p3_out = self.td_p3(p3_in + p4_up)

        p4_out = self.bu_p4(p4_in + p4_td + self.down_p3(p3_out))
        p5_out = self.bu_p5(p5_in + self.down_p4(p4_out))
        return [p3_out, p4_out, p5_out]


class DecoupledDetHead(nn.Module):
    """
    Canonical CropGuard Decoupled Detection Head with Distribution Focal Loss (DFL) bins.
    Per-level forward(p) -> (cls_logits (B, nc, H, W), box_dfl (B, 4*reg_max, H, W)).
    """

    def __init__(self, width: int = 96, nc: int = 11, reg_max: int = 8) -> None:
        super().__init__()
        self.width = width
        self.nc = nc
        self.reg_max = reg_max

        self.cls_stem = nn.Sequential(_DWConvBlock(width), _DWConvBlock(width))
        self.box_stem = nn.Sequential(_DWConvBlock(width), _DWConvBlock(width))
        self.cls_pred = nn.Conv2d(width, nc, kernel_size=1)
        self.box_pred = nn.Conv2d(width, 4 * reg_max, kernel_size=1)

    def forward(self, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c_feat = self.cls_stem(p)
        b_feat = self.box_stem(p)
        return self.cls_pred(c_feat), self.box_pred(b_feat)


class ClassificationHead(nn.Module):
    """
    Canonical CropGuard Multi-Level Classification Head.
    forward(levels=[p3, p4, p5]) -> (logits (B, nc), embedding (B, width)).
    """

    def __init__(self, width: int = 96, nc: int = 11, n_levels: int = 3) -> None:
        super().__init__()
        self.width = width
        self.nc = nc
        self.n_levels = n_levels

        self.proj = nn.Sequential(
            nn.Linear(width * n_levels, width),
            nn.LayerNorm(width),
            nn.SiLU(inplace=True),
        )
        self.fc = nn.Linear(width, nc)

    def forward(
        self, levels: Sequence[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled = [lvl.mean(dim=(-2, -1)) for lvl in levels[: self.n_levels]]
        z_cls = self.proj(torch.cat(pooled, dim=-1))
        logits = self.fc(z_cls)
        return logits, z_cls


class LightHamLiteDecoder(nn.Module):
    """
    Canonical CropGuard Lightweight Hamburger-Lite Segmentation Decoder.
    forward(p3, p4, p5, out_size=(H, W)) -> seg_logits (B, 1, H, W).
    """

    def __init__(self, width: int = 96) -> None:
        super().__init__()
        self.width = width
        self.squeeze = nn.Sequential(
            nn.Conv2d(width * 3, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )
        self.ham_context = nn.Sequential(
            nn.Conv2d(
                width, width, kernel_size=5, padding=2, groups=width, bias=False
            ),
            nn.Conv2d(width, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )
        self.mask_head = nn.Conv2d(width, 1, kernel_size=1)
        self.last_z_seg: Optional[torch.Tensor] = None

    def forward(
        self,
        p3: torch.Tensor,
        p4: torch.Tensor,
        p5: torch.Tensor,
        out_size: Tuple[int, int] = (640, 640),
    ) -> torch.Tensor:
        h3, w3 = p3.shape[-2], p3.shape[-1]
        p4_up = F.interpolate(p4, size=(h3, w3), mode="bilinear", align_corners=False)
        p5_up = F.interpolate(p5, size=(h3, w3), mode="bilinear", align_corners=False)

        feat = self.squeeze(torch.cat([p3, p4_up, p5_up], dim=1))
        feat = feat + self.ham_context(feat)
        self.last_z_seg = feat.mean(dim=(-2, -1))

        mask_80 = self.mask_head(feat)
        if mask_80.shape[-2:] != tuple(out_size):
            return F.interpolate(
                mask_80, size=out_size, mode="bilinear", align_corners=False
            )
        return mask_80


class SeverityHead(nn.Module):
    """
    Canonical CropGuard Severity Head.
    forward(z_s, z_d, z_c, ratio) -> (sev_cont (B, 1) in [0, 1], sev_ord (B, k_ord)).
    """

    def __init__(
        self, z_seg: int = 96, z_det: int = 96, z_cls: int = 96, k_ord: int = 4
    ) -> None:
        super().__init__()
        in_dim = z_seg + z_det + z_cls + 1
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )
        self.cont_head = nn.Linear(64, 1)
        self.ord_head = nn.Linear(64, k_ord)

    def forward(
        self,
        z_s: torch.Tensor,
        z_d: torch.Tensor,
        z_c: torch.Tensor,
        ratio: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if ratio.dim() == 1:
            ratio = ratio.unsqueeze(-1)
        h = self.mlp(torch.cat([z_s, z_d, z_c, ratio], dim=-1))
        sev_cont = torch.sigmoid(self.cont_head(h))
        sev_ord = self.ord_head(h)
        return sev_cont, sev_ord


class CropGuardMultiTask(nn.Module):
    """
    Canonical CropGuardMultiTask patched to support VascuDiffNeck via `neck` parameter.

    Parameters
    ----------
    nc : int, default=11
        Number of disease + healthy classes.
    width : int, default=96
        Feature pyramid channel width.
    pretrained : bool, default=True
        Load ImageNet pretrained FasterNet-T0 backbone weights.
    reg_max : int, default=8
        DFL regression bin count per box side.
    imagenet_norm : bool, default=False
        Normalize input tensor with ImageNet mean/std inside Backbone.
    neck : Optional[nn.Module], default=None
        Custom neck module (e.g. VascuDiffNeck(in_channels=(80, 160, 320), width=width)).
        When None, defaults to BiFPNLite(self.backbone.channels, width) for backward compatibility.
    """

    def __init__(
        self,
        nc: int = 11,
        width: int = 96,
        pretrained: bool = True,
        reg_max: int = 8,
        imagenet_norm: bool = False,
        neck: Optional[Union[nn.Module, str]] = None,
        *,
        num_classes: Optional[int] = None,
        neck_width: Optional[int] = None,
        pde_steps: int = 4,
        pretrained_backbone: Optional[bool] = None,
    ) -> None:
        super().__init__()
        if num_classes is not None:
            nc = num_classes
        if neck_width is not None:
            width = neck_width
        if pretrained_backbone is not None:
            pretrained = pretrained_backbone

        self.nc = nc
        self.width = width
        self.reg_max = reg_max

        self.backbone = Backbone(
            pretrained=pretrained,
            levels=_LEVEL_INDICES,
            allow_random=not pretrained,
            imagenet_norm=imagenet_norm,
        )

        if isinstance(neck, nn.Module):
            self.neck: nn.Module = neck
        elif neck == "vascudiff":
            if VascuDiffNeck is None:
                raise ImportError(
                    "VascuDiffNeck requested via neck='vascudiff', but vascudiff_neck.py could not be imported."
                )
            self.neck = VascuDiffNeck(
                in_channels=tuple(self.backbone.channels),
                width=width,
                pde_steps=pde_steps,
            )
        else:
            self.neck = BiFPNLite(self.backbone.channels, width)

        self.det_head = DecoupledDetHead(width=width, nc=nc, reg_max=reg_max)
        self.cls_head = ClassificationHead(width=width, nc=nc, n_levels=3)
        self.seg_head = LightHamLiteDecoder(width=width)
        self.severity_head = SeverityHead(
            z_seg=width, z_det=width, z_cls=width, k_ord=4
        )

    @staticmethod
    def _build_anchors(
        det_sizes: List[Tuple[int, int]],
        strides: Sequence[int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        anchor_list: List[torch.Tensor] = []
        for (h, w), stride in zip(det_sizes, strides):
            ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) * float(stride)
            xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) * float(stride)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            s_full = torch.full_like(grid_x, float(stride))
            lvl_anchors = torch.stack([grid_x, grid_y, s_full], dim=-1).reshape(-1, 3)
            anchor_list.append(lvl_anchors)
        return torch.cat(anchor_list, dim=0)

    def forward(
        self,
        x: torch.Tensor,
        with_severity: bool = False,
        active_tasks: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        if x.dim() != 4 or x.size(0) == 0:
            raise ValueError(
                f"Expected non-empty 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}"
            )
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        b, _, h_img, w_img = x.shape

        # 1. Backbone -> [C3, C4, C5]
        c3, c4, c5 = self.backbone(x)

        # 2. Neck -> supports both VascuDiffNeck tuple (pyramid, xai_map, metric) and BiFPNLite list [P3, P4, P5]
        neck_out = self.neck([c3, c4, c5])
        if isinstance(neck_out, tuple):
            pyramid, xai_map, pde_metric = neck_out
        else:
            pyramid = neck_out
            xai_map = None
            pde_metric = None

        p3, p4, p5 = pyramid[0], pyramid[1], pyramid[2]

        # 3. Detection across P3, P4, P5 (N_anchors = 80*80 + 40*40 + 20*20 = 8400 at 640x640)
        det_cls_levels: List[torch.Tensor] = []
        det_box_levels: List[torch.Tensor] = []
        det_sizes: List[Tuple[int, int]] = []

        for p_lvl in (p3, p4, p5):
            _, _, h_l, w_l = p_lvl.shape
            det_sizes.append((h_l, w_l))
            cls_l, box_l = self.det_head(p_lvl)
            det_cls_levels.append(
                cls_l.permute(0, 2, 3, 1).reshape(b, h_l * w_l, self.nc)
            )
            det_box_levels.append(
                box_l.permute(0, 2, 3, 1).reshape(b, h_l * w_l, 4 * self.reg_max)
            )

        det_cls = torch.cat(det_cls_levels, dim=1)
        det_box = torch.cat(det_box_levels, dim=1)
        anchors = self._build_anchors(det_sizes, _STRIDES, x.device, x.dtype)

        # 4. Classification & Segmentation
        cls_logits, z_cls = self.cls_head([p3, p4, p5])
        seg_logits = self.seg_head(p3, p4, p5, out_size=(h_img, w_img))

        out: Dict[str, Any] = {
            "det_cls": det_cls,
            "det_box": det_box,
            "det_sizes": det_sizes,
            "cls_logits": cls_logits,
            "z_cls": z_cls,
            "seg_logits": seg_logits,
            "anchors": anchors,
        }

        if xai_map is not None:
            out["xai_map"] = xai_map
        if pde_metric is not None:
            out["pde_metric"] = pde_metric

        # 5. Optional Severity Readout
        if with_severity or (active_tasks is not None and "severity" in active_tasks):
            lesion_prob = torch.sigmoid(seg_logits)
            lesion_ratio = lesion_prob.mean(dim=(1, 2, 3))

            z_s = (
                self.seg_head.last_z_seg
                if self.seg_head.last_z_seg is not None
                else p3.mean(dim=(-2, -1))
            )
            if pde_metric is not None and "anisotropy_ratio" in pde_metric:
                aniso = pde_metric["anisotropy_ratio"]
                centrality = aniso / (aniso.amax(dim=(-2, -1), keepdim=True) + 1e-5)
                z_d = (p3 * (1.0 + 0.1 * centrality)).mean(dim=(-2, -1))
            else:
                z_d = (
                    p3.mean(dim=(-2, -1))
                    + p4.mean(dim=(-2, -1))
                    + p5.mean(dim=(-2, -1))
                ) / 3.0

            sev_cont, sev_ord = self.severity_head(
                z_s, z_d, z_cls, lesion_ratio.unsqueeze(-1)
            )
            out["sev_cont"] = sev_cont.squeeze(-1)
            out["sev_ord"] = sev_ord
            out["lesion_ratio"] = lesion_ratio

        return out
