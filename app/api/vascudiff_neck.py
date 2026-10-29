"""
vascudiff_neck.py
=================
Drop-in Anisotropic Degenerate Porous-Medium PDE Neck (VascuDiffNeck)
replacing BiFPNLite in CropGuard.

Governing Equations
-------------------
1. Steerable Scharr Vascular Orientation Frame on C3 (80x80):
   e_|| = (-G_y, G_x)^T / sqrt(G_x^2 + G_y^2 + eps)
   e_|_ = ( G_x, G_y)^T / sqrt(G_x^2 + G_y^2 + eps)

2. Symmetric Positive-Definite (SPD) Riemannian Vascular Diffusion Tensor:
   D_vasc(x) = k_||(x) (e_|| @ e_||^T) + k_|_(x) (e_|_ @ e_|_^T) in Sym^+(2)
   where 0 < k_min <= k_|_(x) <= k_||(x) <= k_max.

3. Anisotropic Degenerate Porous-Medium Advection-Reaction-Diffusion (ADPME-Op):
   du/dt = div( Phi_{m,eps}(u) * D_vasc(x) grad u )
           - v_xylem(x) . grad u
           + r * u * (1 - sigmoid(u) / K)
   with epsilon-regularized Barenblatt mobility:
   Phi_{m,eps}(u) = clamp(sigmoid(u), min=1e-4)^m,  m >= 1.

4. Zero-Overhead Backward-PDE Flux Residual XAI:
   I_0^XAI(x) = ReLU( u^(K)(x) - sum_{k=0}^{K-1} dt * [div(Phi D grad u^(k)) - v . grad u^(k)] )

Return Contract
---------------
VascuDiffNeck.forward([C3, C4, C5]) -> (pyramid_3levels, xai_80, metric_dict)
  - pyramid_3levels : [P3 (B, 96, 80, 80), P4 (B, 96, 40, 40), P5 (B, 96, 20, 20)]
  - xai_80          : (B, 96, 80, 80)
  - metric_dict     : dict with keys dxx, dxy, dyy, cos_theta, sin_theta,
                      k_para, k_perp, v_xylem, anisotropy_ratio
"""

from typing import Dict, List, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SteerableScharrVascularStem(nn.Module):
    """
    Projects Fasternet-T0 C3 features (80ch @ 80x80) to 96ch neck width and
    extracts rotational Scharr spatial derivatives (G_x, G_y) for vascular tangent alignment.
    """

    def __init__(self, in_channels: int = 80, out_channels: int = 96) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.feature_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.luminance_proj = nn.Conv2d(in_channels, 1, kernel_size=1, bias=True)

        scharr_x = (
            torch.tensor(
                [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
                dtype=torch.float32,
            )
            / 32.0
        )
        scharr_y = scharr_x.t().contiguous()

        self.register_buffer("scharr_x", scharr_x.view(1, 1, 3, 3))
        self.register_buffer("scharr_y", scharr_y.view(1, 1, 3, 3))

    def forward(
        self, c3: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if c3.numel() == 0:
            raise ValueError(
                "SteerableScharrVascularStem received an empty input tensor."
            )
        c3 = torch.clamp(
            torch.nan_to_num(c3.float(), nan=0.0, posinf=20.0, neginf=-20.0),
            min=-20.0,
            max=20.0,
        )

        lum = self.luminance_proj(c3)
        feat_96 = self.feature_proj(c3) + 1e-4 * lum
        lum_pad = F.pad(lum, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(lum_pad, self.scharr_x)
        gy = F.conv2d(lum_pad, self.scharr_y)
        return feat_96, gx, gy


class RiemannianConductanceHead(nn.Module):
    """
    Constructs the Spatially-Varying Symmetric Positive-Definite (SPD)
    Riemannian Vascular Diffusion Tensor Field D_vasc(x) in Sym^+(2).
    """

    def __init__(
        self,
        in_channels: int = 96,
        hidden_channels: int = 32,
        k_min: float = 1e-3,
        k_max: float = 0.22,
    ) -> None:
        super().__init__()
        self.k_min = k_min
        self.k_max = k_max

        self.cond_mlp = nn.Sequential(
            nn.Conv2d(in_channels + 2, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 3, kernel_size=1, bias=True),
        )

    def forward(
        self, feat: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        # Use 1e-4 floor inside sqrt to guarantee bounded derivatives on flat regions
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-4)
        cos_theta = -gy / grad_mag
        sin_theta = gx / grad_mag

        cond_in = torch.cat([feat, gx, gy], dim=1)
        raw = torch.clamp(
            torch.nan_to_num(self.cond_mlp(cond_in), nan=0.0, posinf=15.0, neginf=-15.0),
            min=-15.0,
            max=15.0,
        )

        k_para = self.k_min + (self.k_max - self.k_min) * torch.sigmoid(raw[:, 0:1])
        k_perp = self.k_min + (k_para - self.k_min) * torch.sigmoid(raw[:, 1:2])
        v_xylem = 0.15 * torch.tanh(raw[:, 2:3])

        dxx = k_para * (cos_theta * cos_theta) + k_perp * (sin_theta * sin_theta)
        dxy = (k_para - k_perp) * (cos_theta * sin_theta)
        dyy = k_para * (sin_theta * sin_theta) + k_perp * (cos_theta * cos_theta)

        anisotropy_ratio = k_para / (k_perp + 1e-3)

        return {
            "dxx": dxx,
            "dxy": dxy,
            "dyy": dyy,
            "cos_theta": cos_theta,
            "sin_theta": sin_theta,
            "k_para": k_para,
            "k_perp": k_perp,
            "v_xylem": v_xylem,
            "anisotropy_ratio": anisotropy_ratio,
        }


class AnisotropicDegeneratePMELayer(nn.Module):
    """
    Core Novel Primitive (ADPME-Op):
    Integrates the Anisotropic Degenerate Porous-Medium Reaction-Diffusion PDE
    over K weight-tied finite-volume steps in strict FP32 precision.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 96,
        steps: int = 4,
        dt: float = 0.14,
        init_m: float = 2.0,
        eps_reg: float = 1e-4,
    ) -> None:
        super().__init__()
        self.steps = steps
        self.dt = dt
        self.eps_reg = eps_reg

        self.in_proj = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )

        self.reaction_mixer = nn.Conv2d(
            out_channels, out_channels, kernel_size=1, bias=False
        )
        self.dw_refine = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                groups=out_channels,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

        # Parameterized so m = 1.0 + softplus(raw_m).clamp(max=3.0) in [1.0, 4.0]
        # When init_m <= 1.0 (e.g. Config B linear diffusion ablation), initialize raw_m = -4.0 -> m ~ 1.018
        init_raw_m = -4.0 if init_m <= 1.05 else max(0.1, float(init_m) - 1.0)
        self.raw_m = nn.Parameter(torch.full((1, out_channels, 1, 1), init_raw_m))
        self.raw_r = nn.Parameter(torch.full((1, out_channels, 1, 1), 0.40))
        self.raw_inv_k = nn.Parameter(torch.full((1, out_channels, 1, 1), 0.85))
        self.out_norm = nn.BatchNorm2d(out_channels)

    @staticmethod
    def _conservative_pme_divergence(
        u: torch.Tensor,
        mobility: torch.Tensor,
        dxx: torch.Tensor,
        dxy: torch.Tensor,
        dyy: torch.Tensor,
    ) -> torch.Tensor:
        """
        Zero-sum conservative finite-volume discretization of div(Phi_{m,eps}(u) D_vasc grad u)
        with replicate (zero-flux Neumann J.n = 0) boundary conditions.
        """
        u_pad = F.pad(u, (1, 1, 1, 1), mode="replicate")
        m_pad = F.pad(mobility * dxx, (1, 1, 1, 1), mode="replicate")
        my_pad = F.pad(mobility * dyy, (1, 1, 1, 1), mode="replicate")

        ax_right = 0.5 * (m_pad[:, :, 1:-1, 2:] + m_pad[:, :, 1:-1, 1:-1])
        ax_left = 0.5 * (m_pad[:, :, 1:-1, 1:-1] + m_pad[:, :, 1:-1, :-2])
        ay_down = 0.5 * (my_pad[:, :, 2:, 1:-1] + my_pad[:, :, 1:-1, 1:-1])
        ay_up = 0.5 * (my_pad[:, :, 1:-1, 1:-1] + my_pad[:, :, :-2, 1:-1])

        flux_x = ax_right * (u_pad[:, :, 1:-1, 2:] - u) - ax_left * (
            u - u_pad[:, :, 1:-1, :-2]
        )
        flux_y = ay_down * (u_pad[:, :, 2:, 1:-1] - u) - ay_up * (
            u - u_pad[:, :, :-2, 1:-1]
        )

        uxy = 0.25 * (
            u_pad[:, :, 2:, 2:]
            - u_pad[:, :, :-2, 2:]
            - u_pad[:, :, 2:, :-2]
            + u_pad[:, :, :-2, :-2]
        )
        flux_xy = 2.0 * mobility * dxy * uxy

        return flux_x + flux_y + flux_xy

    def forward(
        self, x: torch.Tensor, metric: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.clamp(
            torch.nan_to_num(x.float(), nan=0.0, posinf=15.0, neginf=-15.0),
            min=-15.0,
            max=15.0,
        )
        u = torch.clamp(self.in_proj(x), min=-15.0, max=15.0)
        _, _, h, w = u.shape

        if metric["dxx"].shape[2:] != (h, w):
            dxx = F.interpolate(
                metric["dxx"], size=(h, w), mode="bilinear", align_corners=False
            )
            dxy = F.interpolate(
                metric["dxy"], size=(h, w), mode="bilinear", align_corners=False
            )
            dyy = F.interpolate(
                metric["dyy"], size=(h, w), mode="bilinear", align_corners=False
            )
            vx = F.interpolate(
                metric["v_xylem"] * metric["cos_theta"],
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            vy = F.interpolate(
                metric["v_xylem"] * metric["sin_theta"],
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
        else:
            dxx = metric["dxx"]
            dxy = metric["dxy"]
            dyy = metric["dyy"]
            vx = metric["v_xylem"] * metric["cos_theta"]
            vy = metric["v_xylem"] * metric["sin_theta"]

        m_exp = 1.0 + F.softplus(self.raw_m).clamp(max=3.0)
        r_rate = F.softplus(self.raw_r).clamp(max=2.0)
        inv_k = F.softplus(self.raw_inv_k).clamp(max=2.0)

        accumulated_transport_flux = torch.zeros_like(u)

        for _ in range(self.steps):
            sig_u = torch.clamp(torch.sigmoid(u), min=self.eps_reg, max=1.0 - 1e-5)
            mobility = sig_u.pow(m_exp)

            div_flux = self._conservative_pme_divergence(u, mobility, dxx, dxy, dyy)

            u_pad = F.pad(u, (1, 1, 1, 1), mode="replicate")
            ux = 0.5 * (u_pad[:, :, 1:-1, 2:] - u_pad[:, :, 1:-1, :-2])
            uy = 0.5 * (u_pad[:, :, 2:, 1:-1] - u_pad[:, :, :-2, 1:-1])
            advection = -(vx * ux + vy * uy)

            reaction = torch.clamp(
                r_rate * self.reaction_mixer(u) * (1.0 - sig_u * inv_k),
                min=-15.0,
                max=15.0,
            )

            transport_delta = torch.clamp(
                self.dt * (div_flux + advection), min=-10.0, max=10.0
            )
            u = u + transport_delta + self.dt * reaction
            u = torch.clamp(
                torch.nan_to_num(u, nan=0.0, posinf=15.0, neginf=-15.0),
                min=-15.0,
                max=15.0,
            )
            accumulated_transport_flux = accumulated_transport_flux + transport_delta

        xai_residual = F.relu(u - accumulated_transport_flux)
        u_refined = torch.nan_to_num(
            u + self.dw_refine(u), nan=0.0, posinf=15.0, neginf=-15.0
        )
        u_out = self.out_norm(u_refined)
        return u_out, xai_residual


class MultiScaleFluxFusion(nn.Module):
    """
    Fuses all 4 multi-scale PME stages [S3(80x80), S4(40x40), S5(20x20), S6(10x10)]
    into a unified 96ch representation and projects to the 3-level pyramid [P3, P4, P5].
    """

    def __init__(self, width: int = 96) -> None:
        super().__init__()
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(width * 4, width * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                width * 2,
                width * 2,
                kernel_size=3,
                padding=1,
                groups=width * 2,
                bias=False,
            ),
            nn.Conv2d(width * 2, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )
        self.p3_Smooth = nn.Conv2d(width, width, kernel_size=1, bias=False)
        self.p4_Smooth = nn.Conv2d(width, width, kernel_size=1, bias=False)
        self.p5_Smooth = nn.Conv2d(width, width, kernel_size=1, bias=False)
        self.p6_Smooth = nn.Conv2d(width, width, kernel_size=1, bias=False)

    def forward(
        self, s3: torch.Tensor, s4: torch.Tensor, s5: torch.Tensor, s6: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        h3, w3 = s3.shape[2], s3.shape[3]
        s4_up = F.interpolate(s4, size=(h3, w3), mode="bilinear", align_corners=False)
        s5_up = F.interpolate(s5, size=(h3, w3), mode="bilinear", align_corners=False)
        s6_up = F.interpolate(s6, size=(h3, w3), mode="bilinear", align_corners=False)

        fused_80 = self.fuse_conv(torch.cat([s3, s4_up, s5_up, s6_up], dim=1))

        p3 = self.p3_Smooth(s3 + fused_80)
        p4 = self.p4_Smooth(
            s4 + F.adaptive_avg_pool2d(fused_80, output_size=s4.shape[2:])
        )
        p6 = self.p6_Smooth(
            s6 + F.adaptive_avg_pool2d(fused_80, output_size=s6.shape[2:])
        )
        p6_to_p5 = F.interpolate(
            p6, size=s5.shape[2:], mode="bilinear", align_corners=False
        )
        p5 = self.p5_Smooth(
            s5
            + F.adaptive_avg_pool2d(fused_80, output_size=s5.shape[2:])
            + 0.25 * p6_to_p5
        )
        return [p3, p4, p5], fused_80


class VascuDiffNeck(nn.Module):
    """
    Complete Drop-In Replacement for BiFPNLite in CropGuard.
    Executes PDE integration in strict FP32 even when called inside an outer FP16 AMP autocast context.
    """

    def __init__(
        self,
        in_channels: Sequence[int] = (80, 160, 320),
        width: int = 96,
        pde_steps: int = 4,
        dt: float = 0.14,
        init_m: float = 2.0,
        eps_reg: float = 1e-4,
    ) -> None:
        super().__init__()
        c3_ch, c4_ch, c5_ch = in_channels
        self.width = width
        self.pde_steps = pde_steps
        self.dt = dt
        self.init_m = init_m
        self.eps_reg = eps_reg

        self.scharr_stem = SteerableScharrVascularStem(c3_ch, width)
        self.metric_head = RiemannianConductanceHead(width)

        self.c4_proj = nn.Sequential(
            nn.Conv2d(c4_ch, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )
        self.c5_proj = nn.Sequential(
            nn.Conv2d(c5_ch, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )

        self.down_80_to_40 = nn.Sequential(
            nn.Conv2d(
                width, width, kernel_size=3, stride=2, padding=1, groups=width, bias=False
            ),
            nn.Conv2d(width, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )
        self.down_40_to_20 = nn.Sequential(
            nn.Conv2d(
                width, width, kernel_size=3, stride=2, padding=1, groups=width, bias=False
            ),
            nn.Conv2d(width, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )
        self.down_20_to_10 = nn.Sequential(
            nn.Conv2d(
                width, width, kernel_size=3, stride=2, padding=1, groups=width, bias=False
            ),
            nn.Conv2d(width, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )

        self.pme_stage_80 = AnisotropicDegeneratePMELayer(
            width, width, steps=pde_steps, dt=dt, init_m=init_m, eps_reg=eps_reg
        )
        self.pme_stage_40 = AnisotropicDegeneratePMELayer(
            width, width, steps=pde_steps, dt=dt, init_m=init_m, eps_reg=eps_reg
        )
        self.pme_stage_20 = AnisotropicDegeneratePMELayer(
            width, width, steps=pde_steps, dt=dt, init_m=init_m, eps_reg=eps_reg
        )
        self.pme_stage_10 = AnisotropicDegeneratePMELayer(
            width, width, steps=pde_steps, dt=dt, init_m=init_m, eps_reg=eps_reg
        )

        self.flux_fusion = MultiScaleFluxFusion(width)

    def forward(
        self, features: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], torch.Tensor, Dict[str, torch.Tensor]]:
        if len(features) != 3:
            raise ValueError(
                f"VascuDiffNeck expects [C3, C4, C5], got {len(features)} tensors."
            )

        dev_type = features[0].device.type if features[0].is_cuda else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            c3 = features[0].float()
            c4 = features[1].float()
            c5 = features[2].float()

            c3_96, gx, gy = self.scharr_stem(c3)
            metric = self.metric_head(c3_96, gx, gy)

            s3, xai_80 = self.pme_stage_80(c3_96, metric)

            s4_in = self.c4_proj(c4) + self.down_80_to_40(s3)
            s4, _ = self.pme_stage_40(s4_in, metric)

            s5_in = self.c5_proj(c5) + self.down_40_to_20(s4)
            s5, _ = self.pme_stage_20(s5_in, metric)

            s6_in = self.down_20_to_10(s5)
            s6, _ = self.pme_stage_10(s6_in, metric)

            pyramid_3levels, _ = self.flux_fusion(s3, s4, s5, s6)
            return pyramid_3levels, xai_80, metric
