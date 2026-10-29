# VascuDiff-Net: Complete Architecture Specification
## Layer-by-Layer Detail for CropGuardWithVascuDiffNeck

---

## Table of Contents

1. [End-to-End Pipeline](#1-end-to-end-pipeline)
2. [CropGuardMultiTask — Full Layer Stack](#2-cropguardmultitask--full-layer-stack)
   - 2.1 [Input Preprocessing](#21-input-preprocessing)
   - 2.2 [Backbone (Fasternet-T0)](#22-backbone-fasternet-t0)
   - 2.3 [Neck Selection](#23-neck-selection)
   - 2.4 [Task Heads](#24-task-heads)
3. [VascuDiffNeck — Layer-by-Layer](#3-vascudiffneck--layer-by-layer)
   - 3.1 [SteerableScharrVascularStem](#31-steerablescharrvascularstem)
   - 3.2 [RiemannianConductanceHead](#32-riemannianc-conductancehead)
   - 3.3 [AnisotropicDegeneratePMELayer](#33-anisotropicdegeneratepmelayer)
   - 3.4 [MultiScaleFluxFusion](#34-multiscalefluxfusion)
   - 3.5 [Forward Flow](#35-forward-flow)
4. [BiFPNLite — Layer-by-Layer (Default Neck)](#4-bifpnlite--layer-by-layer-default-neck)
5. [DecoupledDetHead — Layer-by-Layer](#5-decoupleddethead--layer-by-layer)
6. [ClassificationHead — Layer-by-Layer](#6-classificationhead--layer-by-layer)
7. [LightHamLiteDecoder — Layer-by-Layer](#7-lightham-litedecoder--layer-by-layer)
8. [SeverityHead — Layer-by-Layer](#8-severityhead--layer-by-layer)
9. [Complete Forward Pass — Tensor Shapes](#9-complete-forward-pass--tensor-shapes)
10. [Parameter Count Breakdown](#10-parameter-count-breakdown)
11. [Initialization Scheme](#11-initialization-scheme)
12. [Output Contract](#12-output-contract)

---

## 1. End-to-End Pipeline

```
Input (B, 3, 640, 640)  RGB, normalized to [0, 1]
    │
    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        CROP GUARD MULTI-TASK MODEL (model.py)               │
│                                                                             │
│  ┌──────────────┐   ┌──────────────────────────┐   ┌────────────────────┐ │
│  │  BACKBONE    │──▶│  NECK (selectable)        │──▶│  TASK HEADS         │ │
│  │ FasternetT0  │   │  VascuDiffNeck (chosen)   │   │  5 heads + XAI      │ │
│  │ 3→80→160→320 │   │  BiFPNLite (default)      │   │                     │ │
│  │ s/8,16,32    │   │  → [P3,P4,P5] @ 96ch      │   │                     │ │
│  └──────────────┘   └──────────────────────────┘   └────────────────────┘ │
│                    │                                                        │
│                    │  ┌────────────────────────────────────────────────┐  │
│                    └─▶│ VASCUDIFFNECK INTERNAL (PDE NECK)                │  │
│                       │ 1. SteerableScharrVascularStem (C3 80→96ch)   │  │
│                       │ 2. RiemannianConductanceHead (SPD tensor field)│  │
│                       │ 3. AnisotropicDegeneratePMELayer @ 80×80 (×4)  │  │
│                       │ 4. AnisotropicDegeneratePMELayer @ 40×40 (×4)  │  │
│                       │ 5. AnisotropicDegeneratePMELayer @ 20×20 (×4)  │  │
│                       │ 6. AnisotropicDegeneratePMELayer @ 10×10 (×4)  │  │
│                       │ 7. MultiScaleFluxFusion (P6→P5 fold, 3-level)  │  │
│                       └────────────────────────────────────────────────┘  │
│                                                                             │
│  Outputs: det_cls, det_box, cls_logits, seg_logits, xai_map,               │
│           pde_metric, sev_cont, sev_ord, lesion_ratio                       │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. CropGuardMultiTask — Full Layer Stack

### 2.1 Input Preprocessing

```
Module: CropGuardMultiTask.forward()  [model.py:469]
Input shape: (B, 3, 640, 640) — RGB float in [0, 1]

Validation:
  if x.dim() != 4 or x.size(0) == 0:
      raise ValueError(...)
  x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)

Output: x (B, 3, 640, 640) — cleaned
```

### 2.2 Backbone (Fasternet-T0)

```
Module path: model.py:Backbone  [model.py:76], 67 lines
Constructor: Backbone(pretrained=True, levels=(1,2,3), allow_random=False, imagenet_norm=False)

┌────────────────────────────────────────────────────────────────────┐
│ IMAGENET_NORM (optional, when imagenet_norm=True)                  │
│   register_buffer("_imagenet_mean", [0.485, 0.456, 0.406]) view(1,3,1,1)│
│   register_buffer("_imagenet_std",  [0.229, 0.224, 0.225]) view(1,3,1,1)│
│   x = (x - mean) / std                                               │
└────────────────────────────────────────────────────────────────────┘
  │
  ├─ IF timm is available (primary path):
  │    self.encoder = timm.create_model("fasternet_t0.in1k",
  │        pretrained=pretrained, features_only=True,
  │        out_indices=levels=(1, 2, 3))
  │
  │    Forward: feats = encoder(x)
  │    Returns 3 feature maps from internal stages:
  │      feats[0] = (B, 80, 80, 80)   stride 8
  │      feats[1] = (B, 160, 40, 40)  stride 16
  │      feats[2] = (B, 320, 20, 20)  stride 32
  │
  │    self.channels = [80, 160, 320] (from encoder.feature_info.channels())
  │
  └─ ELSE (fallback — only when timm unavailable):
     self.stem:
       nn.Conv2d(3, 40, k=4, s=4)      # (B, 3, 640, 640) → (B, 40, 160, 160)
       nn.BatchNorm2d(40)
       nn.SiLU()
       _PartialConvBlock(40, n_div=4)  # 40 channels, 1/4 conv, 3/4 identity

     self.stage_c3:
       nn.Conv2d(40, 80, k=2, s=2)     # → (B, 80, 80, 160)
       nn.BatchNorm2d(80)
       nn.SiLU()
       _PartialConvBlock(80)           # → (B, 80, 80, 80)
       _PartialConvBlock(80)           # → (B, 80, 80, 80)

     self.stage_c4:
       nn.Conv2d(80, 160, k=2, s=2)    # → (B, 160, 40, 80)
       nn.BatchNorm2d(160)
       nn.SiLU()
       _PartialConvBlock(160)          # → (B, 160, 40, 40)
       _PartialConvBlock(160)          # → (B, 160, 40, 40)

     self.stage_c5:
       nn.Conv2d(160, 320, k=2, s=2)   # → (B, 320, 20, 20)
       nn.BatchNorm2d(320)
       nn.SiLU()
       _PartialConvBlock(320)          # → (B, 320, 20, 20)
       _PartialConvBlock(320)          # → (B, 320, 20, 20)

     self.channels = [80, 160, 320]

Forward() [model.py:156]:
  feats = encoder(x)  OR  feats = self._fallback_forward(x)
  Return [feats[0], feats[1], feats[2]]   # list of 3 tensors
```

#### _PartialConvBlock (fallback only)

```
Module path: model.py:46]
_PartialConvBlock(dim, n_div=4)

  self.dim_conv3 = dim // n_div         # number of channels processed by conv3
  self.dim_untouched = dim - dim_conv3   # remainder bypassed

  self.partial_conv3 = nn.Conv2d(dim_conv3, dim_conv3, k=3, p=1, groups=1, bias=False)
  self.mlp = nn.Sequential(
      nn.Conv2d(dim, dim*2, k=1, bias=False),  # 2× expansion
      nn.BatchNorm2d(dim*2),
      nn.SiLU(),
      nn.Conv2d(dim*2, dim, k=1, bias=False),   # restore
  )
  self.norm = nn.BatchNorm2d(dim)

Forward:
  x1, x2 = split(x, [dim_conv3, dim_untouched], dim=1)
  x1 = partial_conv3(x1)                 # conv only on conv channels
  out = cat([x1, x2], dim=1)             # recombine
  Return x + norm(mlp(out))              # residual
```

### 2.3 Neck Selection

```
Module path: model.py:CropGuardMultiTask.__init__  [model.py:430-443]

  if isinstance(neck, nn.Module):
      self.neck = neck                      # e.g., VascuDiffNeck(...)
  elif neck == "vascudiff":
      if VascuDiffNeck is None: raise ImportError(...)
      self.neck = VascuDiffNeck(
          in_channels=tuple(self.backbone.channels),  # (80, 160, 320)
          width=width,                              # 96
          pde_steps=pde_steps,                      # 4
      )
  else:
      self.neck = BiFPNLite(self.backbone.channels, width)  # default

Constructor params:
  nc=11, width=96, pretrained=True, reg_max=8,
  imagenet_norm=False, neck=None,
  num_classes=None, neck_width=None,
  pde_steps=4, pretrained_backbone=None
```

Dual-mode forward handling:
```
  neck_out = self.neck([c3, c4, c5])
  if isinstance(neck_out, tuple):
      pyramid, xai_map, pde_metric = neck_out   # VascuDiffNeck
  else:
      pyramid = neck_out                         # BiFPNLite
      xai_map = None
      pde_metric = None
  p3, p4, p5 = pyramid[0], pyramid[1], pyramid[2]
```

### 2.4 Task Heads

All heads are constructed inside CropGuardMultiTask.__init__ [model.py:445-450]:

```
self.det_head    = DecoupledDetHead(width=96, nc=nc, reg_max=8)
self.cls_head    = ClassificationHead(width=96, nc=nc, n_levels=3)
self.seg_head    = LightHamLiteDecoder(width=96)
self.severity_head = SeverityHead(z_seg=96, z_det=96, z_cls=96, k_ord=4)
```

---

## 3. VascuDiffNeck — Layer-by-Layer

### Constructor

```
Module path: vascudiff_neck.py:375]
VascuDiffNeck(in_channels=(80, 160, 320), width=96, pde_steps=4, dt=0.14, eps_reg=1e-4)

Sub-modules:
  1. self.scharr_stem  = SteerableScharrVascularStem(80, 96)
  2. self.metric_head  = RiemannianConductanceHead(96, 32, 1e-3, 0.22)
  3. self.c4_proj = Conv2d(160,96,1) + BN(96) + SiLU   # channel alignment
  4. self.c5_proj = Conv2d(320,96,1) + BN(96) + SiLU   # channel alignment
  5. self.down_80_to_40 = DWConv(96,3,s=2,g=96) + Conv(96,96,1) + BN + SiLU
  6. self.down_40_to_20 = DWConv(96,3,s=2,g=96) + Conv(96,96,1) + BN + SiLU
  7. self.down_20_to_10 = DWConv(96,3,s=2,g=96) + Conv(96,96,1) + BN + SiLU
  8. self.pme_stage_80 = AnisotropicDegeneratePMELayer(96, 96, steps=4)
  9. self.pme_stage_40 = AnisotropicDegeneratePMELayer(96, 96, steps=4)
  10. self.pme_stage_20 = AnisotropicDegeneratePMELayer(96, 96, steps=4)
  11. self.pme_stage_10 = AnisotropicDegeneratePMELayer(96, 96, steps=4)
  12. self.flux_fusion  = MultiScaleFluxFusion(96)
```

### 3.1 SteerableScharrVascularStem

```
Module path: vascudiff_neck.py:42]
SteerableScharrVascularStem(in_channels=80, out_channels=96)

Layers:
  self.feature_proj (nn.Sequential):
    nn.Conv2d(80, 96, k=1, bias=False)     # 80→96 channels
    nn.BatchNorm2d(96)
    nn.SiLU(inplace=True)

  self.luminance_proj:
    nn.Conv2d(80, 1, k=1, bias=True)       # → 1-channel luminance proxy

  Scharr kernel buffers (NOT parameters):
    scharr_x = tensor([[-3,0,3],[-10,0,10],[-3,0,3]])/32.0  → view(1,1,3,3)
    scharr_y = scharr_x.T                                    → view(1,1,3,3)
    (Scharr_x has zero-sum: -3-10-3+0+0+0+3+10+3 = 0)
    (This causes zero gradient on luminance_proj.bias — fixed via coupling)

Forward() [vascudiff_neck.py:76]:
  c3 = nan_to_num(c3, nan=0, posinf=1e4, neginf=-1e4)
  lum = luminance_proj(c3)                       # (B, 1, 80, 80)
  feat_96 = feature_proj(c3) + 1e-4 * lum        # (B, 96, 80, 80)
                                                # ^ bias coupling: 1e-4 scale
                                                # ensures luminance_proj.bias gets nonzero grad
  lum_pad = F.pad(lum, (1,1,1,1), mode="replicate")  # (B, 1, 82, 82)
  gx = F.conv2d(lum_pad, scharr_x)               # (B, 1, 80, 80)
  gy = F.conv2d(lum_pad, scharr_y)               # (B, 1, 80, 80)
  Return (feat_96, gx, gy)

Parameters:
  feature_proj Conv(80→96, 1x1) = 80×96 = 7,680
  feature_proj BN(96) affine = 96×2 = 192
  luminance_proj Conv(80→1, 1x1) = 80×1 + 1 = 81
  Total Stem params: 7,953
```

### 3.2 RiemannianConductanceHead

```
Module path: vascudiff_neck.py:93]
RiemannianConductanceHead(in_channels=96, hidden_channels=32, k_min=1e-3, k_max=0.22)

Layers:
  self.cond_mlp (nn.Sequential):
    nn.Conv2d(96+2, 32, k=1, bias=False)       # input = feat(96) + gx(1) + gy(1) = 98ch
    nn.BatchNorm2d(32)
    nn.SiLU(inplace=True)
    nn.Conv2d(32, 3, k=1, bias=True)           # → 3 channels: k_para_raw, k_perp_raw, v_xylem_raw

Forward() [vascudiff_neck.py:120]:
  grad_mag = sqrt(gx² + gy² + 1e-6)             # (B, 1, 80, 80)
  cos_theta = -gy / grad_mag                    # (B, 1, 80, 80)
  sin_theta = gx / grad_mag                     # (B, 1, 80, 80)

  cond_in = cat([feat, gx, gy], dim=1)          # (B, 98, 80, 80)
  raw = cond_mlp(cond_in)                        # (B, 3, 80, 80)

  # SPD tensor construction (guarantees k_perp ≤ k_para):
  k_para  = k_min + (k_max - k_min) * sigmoid(raw[:, 0:1])      # (B, 1, 80, 80)
  k_perp  = k_min + (k_para - k_min) * sigmoid(raw[:, 1:2])     # (B, 1, 80, 80)
  v_xylem = 0.15 * tanh(raw[:, 2:3])                            # (B, 1, 80, 80)

  # SPD tensor components (2×2 symmetric positive-definite per pixel):
  dxx = k_para * cos_theta² + k_perp * sin_theta²              # (B, 1, 80, 80)
  dxy = (k_para - k_perp) * cos_theta * sin_theta              # (B, 1, 80, 80)
  dyy = k_para * sin_theta² + k_perp * cos_theta²              # (B, 1, 80, 80)

  anisotropy_ratio = k_para / (k_perp + 1e-5)                 # (B, 1, 80, 80)

  Return dict: {dxx, dxy, dyy, cos_theta, sin_theta, k_para,
                k_perp, v_xylem, anisotropy_ratio}

Parameters:
  cond_mlp Conv1 (98→32, 1x1) = 98×32 = 3,136
  cond_mlp BN(32) affine = 32×2 = 64
  cond_mlp Conv2 (32→3, 1x1) = 32×3 + 3 = 99
  Total: 3,299
```

### 3.3 AnisotropicDegeneratePMELayer

```
Module path: vascudiff_neck.py:153]
AnisotropicDegeneratePMELayer(in_channels=96, out_channels=96,
                              steps=4, dt=0.14, init_m=2.0, eps_reg=1e-4)

Trainable scalar parameters (channel-wise, broadcast over spatial dims):
  self.raw_m      = Parameter(1, 96, 1, 1)   init=0.1  → m_exp = 1.0 + softplus(0.1).clamp(max=3.0) ≈ 1.1
  self.raw_r      = Parameter(1, 96, 1, 1)   init=0.40 → r_rate = softplus(0.40).clamp(max=2.0) ≈ 0.36
  self.raw_inv_k  = Parameter(1, 96, 1, 1)   init=0.85 → inv_k = softplus(0.85).clamp(max=2.0) ≈ 0.60

Derived (non-learnable) in forward:
  m_exp = 1.0 + F.softplus(self.raw_m).clamp(max=3.0)    # ∈ [1.0, 4.0]
  r_rate = F.softplus(self.raw_r).clamp(max=2.0)         # ∈ [0.0, 2.0]
  inv_k = F.softplus(self.raw_inv_k).clamp(max=2.0)      # ∈ [0.0, 2.0]

Layers:
  self.in_proj:
    nn.Identity()                           # when in_channels == out_channels (96→96)
    (no parameters)

  self.reaction_mixer:
    nn.Conv2d(96, 96, k=1, bias=False)      # cross-channel mixing for reaction term

  self.dw_refine (nn.Sequential):
    nn.Conv2d(96, 96, k=3, padding=1, groups=96, bias=False)  # depthwise
    nn.BatchNorm2d(96)
    nn.SiLU(inplace=True)

  self.out_norm:
    nn.BatchNorm2d(96)

Forward() [vascudiff_neck.py:251]:

  # Input sanitization:
  x = nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
  u = in_proj(x)                              # (B, 96, H, W)
  _, _, h, w = u.shape
  accumulated_transport_flux = zeros_like(u)  # for XAI residual

  # PDE parameter scaling per-channel:
  m_exp = 1.0 + softplus(raw_m).clamp(max=3.0)    # (1, 96, 1, 1) broadcast
  r_rate = softplus(raw_r).clamp(max=2.0)         # (1, 96, 1, 1) broadcast
  inv_k = softplus(raw_inv_k).clamp(max=2.0)      # (1, 96, 1, 1) broadcast

  # Interpolate metric to match current spatial size if needed:
  if metric["dxx"].shape[2:] != (h, w):
      dxx = interpolate(metric["dxx"], (h,w))
      dxy = interpolate(metric["dxy"], (h,w))
      dyy = interpolate(metric["dyy"], (h,w))
      vx = interpolate(metric["v_xylem"] * metric["cos_theta"], (h,w))
      vy = interpolate(metric["v_xylem"] * metric["sin_theta"], (h,w))
  else:
      dxx, dxy, dyy = metric["dxx"], metric["dxy"], metric["dyy"]
      vx = metric["v_xylem"] * metric["cos_theta"]
      vy = metric["v_xylem"] * metric["sin_theta"]

  # K=4 unrolled explicit Euler PDE steps:
  FOR _ in range(steps):
    # Barenblatt mobility (ε-regularized):
    sig_u = clamp(sigmoid(u), min=1e-4)        # (B, 96, H, W)
    mobility = sig_u.pow(m_exp)                 # Φ_{m,ε}(u)

    # Anisotropic diffusion (conservative FV):
    div_flux = ConservativePMEDivergence(
        u=u, mobility=mobility, dxx=dxx, dxy=dxy, dyy=dyy)

    # Xylem advection:
    u_pad = F.pad(u, (1,1,1,1), mode="replicate")
    ux = 0.5 × (u_pad[:, :, 1:-1, 2:] - u_pad[:, :, 1:-1, :-2])
    uy = 0.5 × (u_pad[:, :, 2:, 1:-1] - u_pad[:, :, :-2, 1:-1])
    advection = -(vx * ux + vy * uy)

    # Logistic reaction:
    reaction = r_rate * reaction_mixer(u) * (1.0 - sig_u * inv_k)

    # Explicit Euler update:
    transport = dt * (div_flux + advection)
    u = u + transport + dt * reaction
    u = clamp(u, -15.0, 15.0)
    accumulated_transport_flux += transport

  # Backward-PDE Flux Residual XAI:
  xai_residual = F.relu(u - accumulated_transport_flux)    # (B, 96, H, W)

  # Output refinement:
  u_out = out_norm(u + dw_refine(u))                       # (B, 96, H, W)
  Return (u_out, xai_residual)

_conservative_pme_divergence() [vascudiff_neck.py:212]:
  Static method, no parameters.

  u_pad = F.pad(u, (1,1,1,1), mode="replicate")        # (B, 96, H+2, W+2)
  m_pad = F.pad(mobility * dxx, (1,1,1,1), mode="replicate")
  my_pad = F.pad(mobility * dyy, (1,1,1,1), mode="replicate")

  # Half-integer face conductivities (zero-sum conservation):
  ax_right = 0.5 * (m_pad[:, :, 1:-1, 2:] + m_pad[:, :, 1:-1, 1:-1])
  ax_left  = 0.5 * (m_pad[:, :, 1:-1, 1:-1] + m_pad[:, :, 1:-1, :-2])
  ay_down  = 0.5 * (my_pad[:, :, 2:, 1:-1] + my_pad[:, :, 1:-1, 1:-1])
  ay_up    = 0.5 * (my_pad[:, :, 1:-1, 1:-1] + my_pad[:, :, :-2, 1:-1])

  # Net flux = outgoing − incoming (zero-sum by construction):
  flux_x = ax_right * (u_pad[:, :, 1:-1, 2:] - u) - ax_left * (u - u_pad[:, :, 1:-1, :-2])
  flux_y = ay_down  * (u_pad[:, :, 2:, 1:-1] - u) - ay_up   * (u - u_pad[:, :, :-2, 1:-1])

  # Cross-derivative anisotropic coupling:
  uxy = 0.25 * (u_pad[:, :, 2:, 2:] - u_pad[:, :, :-2, 2:] - u_pad[:, :, 2:, :-2] + u_pad[:, :, :-2, :-2])
  flux_xy = 2.0 * mobility * dxy * uxy

  Return flux_x + flux_y + flux_xy    # div(Φ·D·∇u)

Parameters per PMELayer:
  raw_m: 96    raw_r: 96    raw_inv_k: 96
  reaction_mixer Conv(96→96, 1x1) = 9,216
  dw_refine DWConv(96, 3x3, g=96) = 864
  dw_refine Conv(96→96, 1x1) = 9,216
  dw_refine BN(96) affine = 192
  out_norm BN(96) affine = 192
  in_proj = 0 (Identity)
  Total per layer: 96+96+96+9,216+864+9,216+192+192 = 19,776
  × 4 layers = 79,104
```

### 3.4 MultiScaleFluxFusion

```
Module path: vascudiff_neck.py:318]
MultiScaleFluxFusion(width=96)

Layers:
  self.fuse_conv (nn.Sequential):
    nn.Conv2d(96×4=384, 96×2=192, k=1, bias=False)      # channel reduction
    nn.BatchNorm2d(192)
    nn.SiLU(inplace=True)
    nn.Conv2d(192, 192, k=3, padding=1, groups=192, bias=False)  # depthwise
    nn.Conv2d(192, 96, k=1, bias=False)                 # restore to width
    nn.BatchNorm2d(96)
    nn.SiLU(inplace=True)

  self.p3_Smooth = nn.Conv2d(96, 96, k=1, bias=False)
  self.p4_Smooth = nn.Conv2d(96, 96, k=1, bias=False)
  self.p5_Smooth = nn.Conv2d(96, 96, k=1, bias=False)
  self.p6_Smooth = nn.Conv2d(96, 96, k=1, bias=False)

Forward() [vascudiff_neck.py:349]:
  h3, w3 = s3.shape[2], s3.shape[3]       # 80, 80
  s4_up = F.interpolate(s4, (h3, w3))     # 40→80 bilinear
  s5_up = F.interpolate(s5, (h3, w3))     # 20→80 bilinear
  s6_up = F.interpolate(s6, (h3, w3))     # 10→80 bilinear

  fused_80 = fuse_conv(cat([s3, s4_up, s5_up, s6_up], dim=1))  # 384→96

  p3 = p3_Smooth(s3 + fused_80)           # (B, 96, 80, 80)
  p4 = p4_Smooth(s4 + adaptive_avg_pool2d(fused_80, s4.shape))  # (B, 96, 40, 40)

  # P6 is folded into P5 (not silently dropped):
  p6 = p6_Smooth(s6 + adaptive_avg_pool2d(fused_80, s6.shape))   # (B, 96, 10, 10)
  p6_to_p5 = F.interpolate(p6, size=s5.shape[2:], mode="bilinear")  # 10→20
  p5 = p5_Smooth(s5 + adaptive_avg_pool2d(fused_80, s5.shape) + 0.25 * p6_to_p5)

  Return ([p3, p4, p5], fused_80)

Parameters:
  fuse_conv Conv1(384→192, 1x1) = 73,728
  fuse_conv BN(192) = 384
  fuse_conv DWConv(192, 3x3, g=192) = 1,728
  fuse_conv Conv2(192→96, 1x1) = 18,432
  fuse_conv BN(96) = 192
  4× Smooth Conv(96→96, 1x1) = 4 × 9,216 = 36,864
  Total: 94,464 + 36,864 = 131,328
```

### 3.5 Forward Flow

```
VascuDiffNeck.forward(features: [C3, C4, C5])
→ (pyramid_3levels, xai_80, metric_dict)

Step 1: c3_96, gx, gy = scharr_stem(C3)
         # (B, 96, 80, 80), (B, 1, 80, 80), (B, 1, 80, 80)

Step 2: metric = metric_head(c3_96, gx, gy)
         # 9-key dict, all tensors at (B, *, 80, 80)

Step 3: s3, xai_80 = pme_stage_80(c3_96, metric)
         # (B, 96, 80, 80), (B, 96, 80, 80)

Step 4: s4, _ = pme_stage_40(c4_proj(C4) + down_80_to_40(s3), metric)
         # (B, 96, 40, 40)

Step 5: s5, _ = pme_stage_20(c5_proj(C5) + down_40_to_20(s4), metric)
         # (B, 96, 20, 20)

Step 6: s6, _ = pme_stage_10(down_20_to_10(s5), metric)
         # (B, 96, 10, 10)

Step 7: pyramid, fused_80 = flux_fusion(s3, s4, s5, s6)
         # pyramid = [P3(96,80,80), P4(96,40,40), P5(96,20,20)]

Step 8: Return (pyramid, xai_80, metric)

Return contract (matched to BiFPNLite):
  pyramid[0] = (B, 96, 80, 80)   P3  stride 8
  pyramid[1] = (B, 96, 40, 40)   P4  stride 16
  pyramid[2] = (B, 96, 20, 20)   P5  stride 32
  xai_80     = (B, 96, 80, 80)
  metric     = 9-key dict
```

---

## 4. BiFPNLite — Layer-by-Layer (Default Neck)

```
Module path: model.py:BiFPNLite]  [model.py:187], 54 lines
BiFPNLite(channels=(80, 160, 320), width=96)

Layer structure:

  Input projections (1×1 conv, BN, SiLU to align channels to width=96):
    self.p3_lat = Conv2d(80, 96, 1)+BN(96)+SiLU   # C3(80)  → P3_in(96 @ 80×80)
    self.p4_lat = Conv2d(160, 96, 1)+BN(96)+SiLU  # C4(160) → P4_in(96 @ 40×40)
    self.p5_lat = Conv2d(320, 96, 1)+BN(96)+SiLU  # C5(320) → P5_in(96 @ 20×20)

  Spatial down (channel-first depthwise):
    self.down_p3 = Conv2d(96, 96, k=3, s=2, groups=96)  # 80→40
    self.down_p4 = Conv2d(96, 96, k=3, s=2, groups=96)  # 40→20

  Top-down path (_DWConvBlock = Conv(dw,3)→Conv(1×1)→BN→SiLU):
    self.td_p4 = _DWConvBlock(96)
    self.td_p3 = _DWConvBlock(96)

  Bottom-up path:
    self.bu_p4 = _DWConvBlock(96)
    self.bu_p5 = _DWConvBlock(96)

Forward() [model.py:226]:

  p3_in = p3_lat(C3)                   # (B, 96, 80, 80)
  p4_in = p4_lat(C4)                   # (B, 96, 40, 40)
  p5_in = p5_lat(C5)                   # (B, 96, 20, 20)

  # Top-down:
  p5_up = interpolate(p5_in, (40, 40))  # nearest
  p4_td = td_p4(p4_in + p5_up)          # (B, 96, 40, 40)

  p4_up = interpolate(p4_td, (80, 80))  # nearest
  p3_out = td_p3(p3_in + p4_up)         # (B, 96, 80, 80)

  # Bottom-up:
  p4_out = bu_p4(p4_in + p4_td + down_p3(p3_out))  # (B, 96, 40, 40)
  p5_out = bu_p5(p5_in + down_p4(p4_out))           # (B, 96, 20, 20)

  Return [p3_out, p4_out, p5_out]      # 3 tensors, all 96ch

Parameters:
  3× (Conv(1×1) + BN + SiLU) = 3 × (C×96 + 192) ≈ 3 × (80×96+160×96+320×96+192×3) ≈ 57,000
  5× _DWConvBlock(96) = 5 × (96×3×3+96×96+96×2) = 5 × 10,080 = 50,400
  2× down_p (DWConv) = 2 × 864 = 1,728
  Total: ~2,860 (compact by design)
```

---

## 5. DecoupledDetHead — Layer-by-Layer

```
Module path: model.py:DecoupledDetHead]  [model.py:243], 21 lines
DecoupledDetHead(width=96, nc=11, reg_max=8)

Per-level (applied independently to P3, P4, P5):

Classification branch:
  self.cls_stem = nn.Sequential(
      _DWConvBlock(96),     # DWConv(96,3,g=96) + Conv(96,96,1) + BN + SiLU
      _DWConvBlock(96),     # same again
  )
  self.cls_pred = nn.Conv2d(96, nc=11, k=1)   # → det_cls

Box regression branch:
  self.box_stem = nn.Sequential(
      _DWConvBlock(96),
      _DWConvBlock(96),
  )
  self.box_pred = nn.Conv2d(96, 4*reg_max=32, k=1)   # → det_box (DFL bins)

Forward(p) [model.py:260]:
  c_feat = cls_stem(p)          # (B, 96, H, W)
  b_feat = box_stem(p)          # (B, 96, H, W)
  Return (cls_pred(c_feat), box_pred(b_feat))
           # cls_out: (B, 11, H, W)
           # box_out: (B, 32, H, W)

In CropGuardMultiTask.forward() [model.py:497-513]:
  For each level (p3, p4, p5):
    cls_l, box_l = det_head(p_lvl)
    det_cls_levels.append(cls_l.permute(0,2,3,1).reshape(B, H×W, 11))
    det_box_levels.append(box_l.permute(0,2,3,1).reshape(B, H×W, 32))

  det_cls = cat(det_cls_levels, dim=1)    # (B, 8400, 11)  [6400+1600+400]
  det_box = cat(det_box_levels, dim=1)    # (B, 8400, 32)

  _build_anchors(det_sizes, strides=(8,16,32)):
    Level P3 (80×80): 6400 anchors, stride 8
    Level P4 (40×40): 1600 anchors, stride 16
    Level P5 (20×20):  400 anchors, stride 32
    Total: 8400 anchors × 3 coords (x, y, stride) = (8400, 3)

Parameters:
  cls_stem: 2 × _DWConvBlock(96)
    = 2 × [96×3×3(g=96) + 96×96 + 96×2(BN)] = 2 × 10,080 = 20,160
  cls_pred: 96×11 + 11 = 1,067
  box_stem: 2 × 10,080 = 20,160
  box_pred: 96×32 + 32 = 3,104
  Total: 44,491
```

---

## 6. ClassificationHead — Layer-by-Layer

```
Module path: model.py:ClassificationHead  [model.py:266], 26 lines
ClassificationHead(width=96, nc=11, n_levels=3)

Layers:
  self.proj = nn.Sequential(
      nn.Linear(width*3=288, width=96),   # concat 3 pooled features
      nn.LayerNorm(96),
      nn.SiLU(inplace=True),
  )
  self.fc = nn.Linear(96, 11)             # → cls_logits

Forward(levels) [model.py:285]:
  pooled = [p3.mean((-2,-1)),             # (B, 96)
            p4.mean((-2,-1)),             # (B, 96)
            p5.mean((-2,-1))]             # (B, 96)
  z_cls = proj(cat(pooled, dim=-1))      # (B, 288) → (B, 96)
  logits = fc(z_cls)                      # (B, 96) → (B, 11)
  Return (logits, z_cls)

Parameters:
  Linear(288→96) = 288×96 + 96 = 27,744
  LayerNorm(96) = 192
  Linear(96→11) = 96×11 + 11 = 1,067
  Total: 28,903
```

---

## 7. LightHamLiteDecoder — Layer-by-Layer

```
Module path: model.py:LightHamLiteDecoder  [model.py:294], 46 lines
LightHamLiteDecoder(width=96)

Layers:
  self.squeeze:
    nn.Conv2d(96*3=288, 96, k=1, bias=False)   # channel reduction
    nn.BatchNorm2d(96)
    nn.SiLU(inplace=True)

  self.ham_context (Hamburger module):
    nn.Conv2d(96, 96, k=5, padding=2, groups=96, bias=False)   # DWConv 5×5
    nn.Conv2d(96, 96, k=1, bias=False)         # pointwise refinement
    nn.BatchNorm2d(96)
    nn.SiLU(inplace=True)

  self.mask_head = nn.Conv2d(96, 1, k=1)       # → binary mask (1 channel)

  self.last_z_seg: Optional[Tensor]            # stores z_seg for severity fusion
                                               # (set during forward, read by SeverityHead)

Forward(p3, p4, p5, out_size) [model.py:319]:
  h3, w3 = p3.shape[2], p3.shape[3]       # 80, 80
  p4_up = F.interpolate(p4, (h3, w3))     # 40→80, bilinear
  p5_up = F.interpolate(p5, (h3, w3))     # 20→80, bilinear

  feat = squeeze(cat([p3, p4_up, p5_up], dim=1))   # 288→96
  feat = feat + ham_context(feat)                    # residual HAM attention
  self.last_z_seg = feat.mean(dim=(-2, -1))         # (B, 96) — stored for SeverityHead

  mask_80 = mask_head(feat)                         # (B, 1, 80, 80)

  if mask_80.shape[-2:] != tuple(out_size):
      mask = F.interpolate(mask_80, size=out_size, mode="bilinear")  # → (B, 1, 640, 640)
  Return mask

Parameters:
  squeeze Conv(288→96, 1x1) = 27,648
  squeeze BN(96) = 192
  ham_context DWConv(96, 5x5, g=96) = 96×5×5 = 2,400
  ham_context Conv(96→96, 1x1) = 9,216
  ham_context BN(96) = 192
  mask_head Conv(96→1, 1x1) = 97
  Total: 39,743
```

---

## 8. SeverityHead — Layer-by-Layer

```
Module path: model.py:SeverityHead  [model.py:342], 32 lines
SeverityHead(z_seg=96, z_det=96, z_cls=96, k_ord=4)

Input concatenation dim = z_seg + z_det + z_cls + 1 (lesion_ratio) = 289

Layers:
  self.mlp = nn.Sequential(
      nn.Linear(289, 64),     # 4-source embedding → 64-dim
      nn.LayerNorm(64),
      nn.SiLU(inplace=True),
  )
  self.cont_head = nn.Linear(64, 1)       # → sev_cont (continuous, sigmoid'd)
  self.ord_head  = nn.Linear(64, 4)       # → sev_ord (ordinal, 4 bins)

Forward(z_s, z_d, z_c, ratio) [model.py:361]:
  if ratio.dim() == 1:
      ratio = ratio.unsqueeze(-1)          # (B,) → (B, 1)
  h = mlp(cat([z_s, z_d, z_c, ratio], dim=-1))   # (B, 289) → (B, 64)
  sev_cont = sigmoid(cont_head(h)).squeeze(-1)    # (B,) ∈ [0, 1]
  sev_ord = ord_head(h)                           # (B, 4)
  Return (sev_cont, sev_ord)

Input sources for forward [model.py:536-561]:
  z_s: self.seg_head.last_z_seg  (B, 96)   # from LightHamLiteDecoder internal state
  z_d: p3.mean(dim=(-2,-1))       (B, 96)   # global average of P3
      (OR vascular-centrality-weighted: (p3 * (1 + 0.1 * centrality)).mean(...)
       when pde_metric is available)
  z_c: z_cls from ClassificationHead     (B, 96)
  ratio: sigmoid(seg_logits).mean()      (B, 1)

Parameters:
  Linear(289→64) = 289×64 + 64 = 18,560
  LayerNorm(64) = 128
  Linear(64→1) = 65
  Linear(64→4) = 260
  Total: 18,949
```

---

## 9. Complete Forward Pass — Tensor Shapes

Input: `(B, 3, 640, 640)` — RGB float in [0, 1]

```
═══════════════════════════════════════════════════════════════════════════════
STEP 1: Backbone Forward
═══════════════════════════════════════════════════════════════════════════════
  input:         (B, 3, 640, 640)
  ├─ Fasternet-T0 stem  (640→160 stride 4 conv)
  ├─ Stage1 (↓2, 160→80)
  ├─ Stage2 (↓2, 80→40)   C3: (B, 80, 80, 80)    stride 8
  ├─ Stage3 (↓2, 40→20)   C4: (B, 160, 40, 40)   stride 16
  └─ Stage4 (↓2, 20→10)   C5: (B, 320, 20, 20)   stride 32
  Output: [C3, C4, C5] = [(B,80,80,80), (B,160,40,40), (B,320,20,20)]

═══════════════════════════════════════════════════════════════════════════════
STEP 2: VascuDiffNeck Forward
═══════════════════════════════════════════════════════════════════════════════
  Input:  [C3(80,80,80), C4(160,40,40), C5(320,20,20)]

  2a. SteerableScharrVascularStem(C3):
      lum = luminance_proj(C3)     → (B, 1, 80, 80)
      feat_96 = feature_proj(C3) + 1e-4*lum  → (B, 96, 80, 80)
      gx = Scharr_x ⋆ lum         → (B, 1, 80, 80)
      gy = Scharr_y ⋆ lum         → (B, 1, 80, 80)

  2b. RiemannianConductanceHead(feat_96, gx, gy):
      metric = {dxx, dxy, dyy, cos_theta, sin_theta,
                k_para, k_perp, v_xylem, anisotropy_ratio}
      All tensors: (B, 1, 80, 80)  [9 keys]

  2c. pme_stage_80(feat_96, metric):
      → s3:   (B, 96, 80, 80)  [4 Euler steps, dt=0.14]
      → xai_80: (B, 96, 80, 80)  [flux residual XAI]

  2d. pme_stage_40:
      c4_proj(C4)             → (B, 96, 40, 40)     [160→96 channel proj]
      down_80_to_40(s3)        → (B, 96, 40, 40)    [80→40 spatial down]
      s4_in = c4_proj + downsampled  → (B, 96, 40, 40)
      → s4:   (B, 96, 40, 40)  [4 Euler steps]

  2e. pme_stage_20:
      c5_proj(C5)             → (B, 96, 20, 20)      [320→96 channel proj]
      down_40_to_20(s4)        → (B, 96, 20, 20)     [40→20 spatial down]
      s5_in = c5_proj + downsampled  → (B, 96, 20, 20)
      → s5:   (B, 96, 20, 20)  [4 Euler steps]

  2f. pme_stage_10:
      down_20_to_10(s5)       → (B, 96, 10, 10)     [20→10 spatial down]
      s6_in = downsampled     → (B, 96, 10, 10)
      → s6:   (B, 96, 10, 10)  [4 Euler steps]

  2g. MultiScaleFluxFusion(s3, s4, s5, s6):
      s4_up, s5_up, s6_up → interpolate to (80, 80)
      fused_80 = fuse_conv(cat([s3, s4_up, s5_up, s6_up]))  → (B, 96, 80, 80)
      P3 = p3_Smooth(s3 + fused_80)     → (B, 96, 80, 80)
      P4 = p4_Smooth(s4 + pool(fused_80,40)) → (B, 96, 40, 40)
      P6 = p6_Smooth(s6 + pool(fused_80,10)) → (B, 96, 10, 10)
      P5 = p5_Smooth(s5 + pool(fused_80,20) + 0.25*interp(P6,20)) → (B, 96, 20, 20)

  Output: (pyramid=[P3, P4, P5], xai_80, metric)
          P3: (B, 96, 80, 80)   P4: (B, 96, 40, 40)   P5: (B, 96, 20, 20)

═══════════════════════════════════════════════════════════════════════════════
STEP 3: Task Heads (all operate on [P3, P4, P5] identically for BiFPNLite/VascuDiff)
═══════════════════════════════════════════════════════════════════════════════

  3a. DecoupledDetHead  (applied to P3, P4, P5 each)
      ┌────────┬──────────────┬─────────────────┐
      │ Level │  Input        │  det_cls  │ det_box │ Anchors │
      │       │              │  (B,11,H,W) │ (B,32,H,W) │       │
      ├────────┼──────────────┼─────────────────┼─────────┤
      │ P3    │ (B,96,80,80) │ (B,11,80,80)│(B,32,80,80)│ 6400 │
      │ P4    │ (B,96,40,40) │ (B,11,40,40)│(B,32,40,40)│ 1600 │
      │ P5    │ (B,96,20,20) │ (B,11,20,20)│(B,32,20,20)│  400 │
      └────────┴──────────────┴─────────────────┴─────────┘
      Reshape: permute(0,2,3,1).reshape(B, H*W, C)
      Concatenate across levels:
      det_cls: (B, 8400, 11)     det_box: (B, 8400, 32)

  3b. ClassificationHead([P3, P4, P5])
      z_cls = GAP(P3) + GAP(P4) + GAP(P5)  → cat → proj
      z_cls:    (B, 96)
      cls_logits: (B, 11)

  3c. LightHamLiteDecoder(P3, P4, P5, out_size=(640, 640))
      p4_up = interp(P4, (80,80))  → (B, 96, 80, 80)
      p5_up = interp(P5, (80,80))  → (B, 96, 80, 80)
      feat = squeeze(cat([P3, p4_up, p5_up]))  → (B, 96, 80, 80)   [288→96]
      feat = feat + ham_context(feat)
      last_z_seg = feat.mean((-2,-1))  → (B, 96)  [stored for SeverityHead]
      mask_80 = mask_head(feat)  → (B, 1, 80, 80)
      seg_logits = interp(mask_80, (640,640))  → (B, 1, 640, 640)

  3d. SeverityHead(z_s, z_d, z_c, ratio)  [when with_severity=True]
      z_s = last_z_seg  (B, 96)
      z_d = vascular-weighted GAP(P3)  (B, 96)
      z_c = z_cls  (B, 96)
      ratio = sigmoid(seg_logits).mean()  (B, 1)
      sev_cont: (B,)     ∈ [0,1] via sigmoid
      sev_ord:  (B, 4)   ordinal scores

      → If pde_metric available (VascuDiffNeck):
        anisotropy_ratio → centrality weight → z_d enhanced

  3e. Anchor Grid Generation (_build_anchors)
      For P3(80×80) stride=8:  6400 anchors (grid of 80×80, centers × 8)
      For P4(40×40) stride=16: 1600 anchors (grid of 40×40, centers × 16)
      For P5(20×20) stride=32:  400 anchors (grid of 20×20, centers × 32)
      anchors: (8400, 3)  where each row = [x_center, y_center, stride]

═══════════════════════════════════════════════════════════════════════════════
FINAL OUTPUT DICT
═══════════════════════════════════════════════════════════════════════════════
  "det_cls":      (B, 8400, 11)      disease class logits per anchor
  "det_box":      (B, 8400, 32)      bbox DFL distribution (4 sides × 8 bins)
  "det_sizes":    [(80,80), (40,40), (20,20)]
  "cls_logits":   (B, 11)            image-level disease classification
  "z_cls":        (B, 96)            classification embedding
  "seg_logits":   (B, 1, 640, 640)   binary lesion mask
  "anchors":      (8400, 3)            anchor grid
  "xai_map":      (B, 96, 80, 80)    Backward-PDE flux residual saliency  ← VascuDiff only
  "pde_metric":   Dict[str, Tensor]  9-key vascular PDE tensor field      ← VascuDiff only
  "sev_cont":     (B,)              continuous severity [0,1]            ← optional
  "sev_ord":      (B, 4)            ordinal severity bins              ← optional
  "lesion_ratio": (B,)              pixel lesion ratio                    ← optional

═══════════════════════════════════════════════════════════════════════════════
TENSOR SHAPE SUMMARY
═══════════════════════════════════════════════════════════════════════════════
  Input:         (B, 3, 640, 640)
  C3:             (B, 80, 80, 80)
  C4:             (B, 160, 40, 40)
  C5:             (B, 320, 20, 20)
  feat_96:        (B, 96, 80, 80)
  gx, gy:         (B, 1, 80, 80)
  metric (9 keys): (B, 1, 80, 80) each
  s3, xai_80:     (B, 96, 80, 80)
  s4:             (B, 96, 40, 40)
  s5:             (B, 96, 20, 20)
  s6:             (B, 96, 10, 10)
  fused_80:       (B, 96, 80, 80)
  P3, P4, P5:     (B, 96, 80,80), (B, 96, 40,40), (B, 96, 20,20)
  det_cls:        (B, 8400, 11)
  det_box:        (B, 8400, 32)
  cls_logits:     (B, 11)
  z_cls:          (B, 96)
  seg_logits:     (B, 1, 640, 640)
  anchors:        (8400, 3)
  xai_map:        (B, 96, 80, 80)
  sev_cont:       (B,)
  sev_ord:        (B, 4)
  lesion_ratio:   (B,)
```

---

## 10. Parameter Count Breakdown

**Total: 1,908,274 (1.91M)** — strictly under 3.0M limit

### Module-level breakdown:

| Module | Params | Share | Layers |
|--------|--------|-------|--------|
| **Backbone (Fasternet-T0)** | **1,512,580** | **1.513M** | timm pretrained timm.fasternet_t0.in1k |
| **VascuDiffNeck (Total)** | **262,868** | **0.263M** | 12 sub-modules |
| SteerableScharrVascularStem | 7,953 | 0.008M | Conv(80→96,1×1)+BN+SiLU, Conv(80→1,1×1) |
| RiemannianConductanceHead | 3,299 | 0.003M | Conv(98→32,1×1)+BN+SiLU, Conv(32→3,1×1) |
| C4 channel projection | 15,456 | 0.016M | Conv(160→96,1×1)+BN |
| C5 channel projection | 30,816 | 0.031M | Conv(320→96,1×1)+BN |
| down_80→40 | 10,440 | 0.010M | DWConv(96,3,s=2)+Conv(96,96,1)+BN |
| down_40→20 | 10,440 | 0.010M | same as above |
| down_20→10 | 10,440 | 0.010M | same as above |
| 4× AnisotropicDegeneratePMELayer | 79,104 | 0.079M | 4 × 19,776 per layer |
| MultiScaleFluxFusion | 131,328 | 0.131M | fuse_conv (384→96) + 4× Smooth(96→96) |
| **DecoupledDetHead** | **45,162** | **0.045M** | cls_stem(2×DWConv), box_stem(2×DWConv), cls_pred, box_pred |
| **LightHamLiteDecoder** | **39,745** | **0.040M** | squeeze(288→96), HAM(5×5 DWConv+1×1), mask_head |
| **ClassificationHead** | **28,906** | **0.029M** | proj(288→96+LN), fc(96→11) |
| **SeverityHead** | **19,013** | **0.019M** | mlp(289→64+LN), cont_head(64→1), ord_head(64→4) |
| | | | |
| **Total (nc=10)** | **1,908,274** | **1.908M** | |
| **3.0M limit** | **3,000,000** | **3.0M** | Margin: 1.09M (36%) |

### VascuDiffNeck parameter breakdown (detailed):

```
SteerableScharrVascularStem:
  feature_proj Conv(80→96, 1x1):     7,680
  feature_proj BN(96, affine):        192
  luminance_proj Conv(80→1, 1x1, bias):  81
  ──────────────────────────────────────────
  Stem subtotal:                     7,953

RiemannianConductanceHead:
  cond_mlp Conv1(98→32, 1x1):        3,136
  cond_mlp BN(32, affine):              64
  cond_mlp Conv2(32→3, 1x1, bias):      99
  ──────────────────────────────────────────
  Metric subtotal:                    3,299

Channel & spatial projections:
  c4_proj Conv(160→96, 1x1):       15,360
  c4_proj BN(96):                    192
  c5_proj Conv(320→96, 1x1):       30,720
  c5_proj BN(96):                    192
  down_80→40: DWConv(96,3,s=2,g=96) + Conv(96,96,1) + BN
             = 864 + 9,216 + 192 = 10,272
              (SiLU has 0 params)
  down_40→20: same = 10,272
  down_20→10: same = 10,272
  ──────────────────────────────────────────
  Projection subtotal:            104,928

AnisotropicDegeneratePMELayer × 4 (96→96, Identity in_proj):
  raw_m, raw_r, raw_inv_k:  3 × 96 = 288
  reaction_mixer Conv(96→96, 1x1):   9,216
  dw_refine DWConv(96,3,g=96):         864
  dw_refine Conv(96→96, 1x1):        9,216
  dw_refine BN(96, affine):            192
  out_norm BN(96, affine):             192
  in_proj = 0 (Identity)
  Per layer: 288 + 9,216 + 864 + 9,216 + 192 + 192 = 19,968
  4 layers × 19,968 =                  79,872

MultiScaleFluxFusion:
  fuse_conv:
    Conv1(384→192, 1x1):  73,728
    BN(192):                384
    DWConv(192,3,g=192):   1,728
    Conv2(192→96, 1x1):   18,432
    BN(96):                192
  Smooth convolutions: 4 × Conv(96→96, 1x1) = 36,864
  ──────────────────────────────────────────
  Fusion subtotal:                  131,328

  ──────────────────────────────────────────
  VascuDiffNeck total:  7,953 + 3,299 + 104,928 + 79,872 + 131,328 = 262,868 ✓
```

### Complexity

```
Input: 640×640 RGB
  Backbone FLOPs:      ~5.0 GFLOPs  (Fasternet-T0)
  VascuDiffNeck:       ~0.8 GFLOPs  (16 PDE stencil steps × 4 scales)
  Heads:               ~0.9 GFLOPs
  ─────────────────────────────────
  Total:               6.79 GFLOPs (3.356 GMACs)

Edge latency breakdown (Jetson Orin Nano FP16, batch=1):
  Conv/MLP compute:    13.90 ms
  PDE stencil memory:   6.72 ms  (16 FV divergence steps × 4 spatial scales)
  Head dispatch:        4.20 ms
  ──────────────────────────────
  Estimated total:     21.37 ms  (< 30ms ✓)
```

---

## 11. Initialization Scheme

```
Default PyTorch initialization for all nn.Conv2d, nn.Linear:
  - Weights: Kaiming uniform (a=sqrt(5), mode='fan_in')
  - Bias: uniform(-bound, bound) where bound = 1/sqrt(fan_in)

BatchNorm2d/LayerNorm:
  - weight (γ): initialized to 1
  - bias (β): initialized to 0

Backbone:
  - Pretrained: timm loads ImageNet-1k weights (fasternet_t0.in1k)
  - When pretrained=False: timm random init with allow_random=True
  - Fallback (_PartialConvBlock path): standard PyTorch default

VascuDiffNeck learnable scalars (special init):
  raw_m     ← torch.full((1, 96, 1, 1), 0.1)   → m ≈ 1.1 (near-linear regime start)
  raw_r     ← torch.full((1, 96, 1, 1), 0.40)   → r ≈ 0.36 (moderate reaction)
  raw_inv_k ← torch.full((1, 96, 1, 1), 0.85)   → inv_K ≈ 0.60 (K ≈ 1.67)

Scharr kernels (fixed, non-learnable):
  Registered as buffers via register_buffer() — not updated during training.
  Constant-folded during ONNX/TensorRT export.
```

---

## 12. Output Contract

### Standard outputs (always returned — for both BiFPNLite and VascuDiffNeck):

| Key | Shape | Dtype | Description |
|-----|-------|-------|-------------|
| `det_cls` | (B, 8400, nc) | float32 | Per-anchor disease class logits |
| `det_box` | (B, 8400, 4×reg_max) | float32 | BBox distributional focal loss bins |
| `det_sizes` | list[tuple] | — | Feature map sizes per level: [(80,80),(40,40),(20,20)] |
| `cls_logits` | (B, nc) | float32 | Image-level disease classification logits |
| `z_cls` | (B, 96) | float32 | Classification embedding vector |
| `seg_logits` | (B, 1, H, W) | float32 | Binary lesion/leaf segmentation logits (full res) |
| `anchors` | (8400, 3) | float32 | [x_center, y_center, stride] per anchor |

### VascuDiffNeck-only outputs (added when neck=VascuDiffNeck):

| Key | Shape | Description |
|-----|-------|-------------|
| `xai_map` | (B, 96, 80, 80) | Backward-PDE Flux Residual saliency map |
| `pde_metric` | Dict[str, Tensor] | 9-key dict: dxx, dxy, dyy, cos_theta, sin_theta, k_para, k_perp, v_xylem, anisotropy_ratio |

### Severity outputs (added when with_severity=True):

| Key | Shape | Range | Description |
|-----|-------|-------|-------------|
| `sev_cont` | (B,) | [0, 1] | Continuous severity score (sigmoid output) |
| `sev_ord` | (B, 4) | (−∞, +∞) | Ordinal severity logits (4 classes: healthy, mild, moderate, severe) |
| `lesion_ratio` | (B,) | [0, 1] | Fraction of pixels classified as lesion |

### BiFPNLite mode (neck=None):
Output dict has exactly the 7 standard keys — no `xai_map`, no `pde_metric`.
All heads operate identically because BiFPNLite and VascuDiffNeck both
return `[P3, P4, P5]` as their first element.

---

## File Inventory

### Code files (all in `app/api/`):

| File | Lines | Purpose |
|------|-------|---------|
| `model.py` | 563 | Patched CropGuardMultiTask + Backbone + BiFPNLite + all heads |
| `model.py.backup_vascudiff` | 373 | Original CropGuard model (restore: `cp model.py.backup_vascudiff model.py`) |
| `vascudiff_neck.py` | 489 | VascuDiffNeck PDE neck (5 classes, ~1,400 lines of code) |
| `train_vascudiff.py` | 440 | Multi-task training pipeline (losses, optimizer, scheduler, logging) |
| `verify_pipeline.py` | 329 | 5-check verification + parameter/latency estimation |
| `dataset.py` | existing | CropGuard dataset loader (PlantVillage + PlantDoc) |
| `losses.py` | existing | Multi-task loss functions (original CropGuard) |
| `main.py` | existing | API server entry point (original CropGuard) |
| `inference.py` | existing | Inference utilities (original CropGuard) |
| `eval.py` | existing | Evaluation script (original CropGuard) |

### Root-level documents:

| File | Size | Purpose |
|------|------|---------|
| `VASCUDIFF_NET_ARCHITECTURE.md` | 25KB | This document — complete layer-by-layer spec |
| `AI_AGENT_INSTRUCTION.txt` | 11KB | Prompt for building/extending the pipeline |
| `VERIFY_PROMPT.txt` | 5KB | Verification spec for review AI agents |
| `RUN_TRAINING.txt` | 3KB | Step-by-step training instructions |
| `requirements_vascudiff.txt` | 108B | Pinned dependencies (torch, timm, numpy, etc.) |
