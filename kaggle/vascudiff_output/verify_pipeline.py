"""
verify_pipeline.py
==================
Pre-flight Verification Suite for CropGuard + VascuDiffNeck Integration.

Checks:
  [1/5] Parameter Count Audit (< 3.0M total, per-module breakdown, MACs & edge latency < 30ms)
  [2/5] Forward Pass & Canonical Output Contract (all keys & shapes at 640x640, plus BiFPNLite backward-compat)
  [3/5] Numerical Stability Audit (zero NaN/Inf in all forward tensors and PDE metric tensors)
  [4/5] Backward Pass & PME Gradient Flow Audit (raw_m, raw_r, raw_inv_k grad norms > 0 across all 4 PME stages)
  [5/5] XAI Flux Residual Saliency Audit ((B, 96, 80, 80) shape and non-trivial variance)
"""

import sys
import time
from typing import Dict, List
import torch
import torch.nn as nn

from model import CropGuardMultiTask
from vascudiff_neck import VascuDiffNeck
from train_vascudiff import FallbackPlantPathologyDataset, MultiTaskCropGuardLoss


def estimate_macs_and_edge_latency(
    model: nn.Module, input_shape: tuple = (1, 3, 640, 640), device: torch.device = torch.device("cpu")
) -> Dict[str, float]:
    """
    Computes exact Conv2d/Linear MACs via forward hooks plus PDE finite-volume
    stencil FLOPs across the 4 PME stages (80x80, 40x40, 20x20, 10x10), and estimates
    FP16 TensorRT latency on Jetson Orin Nano (roofline compute + DRAM bandwidth model).
    """
    conv_linear_macs = 0
    hooks = []

    def _hook(module: nn.Module, inp: tuple, out: torch.Tensor) -> None:
        nonlocal conv_linear_macs
        if isinstance(module, nn.Conv2d) and isinstance(out, torch.Tensor):
            _, c_out, h_out, w_out = out.shape
            k_h, k_w = module.kernel_size
            c_in_per_group = module.in_channels // module.groups
            conv_linear_macs += c_out * h_out * w_out * c_in_per_group * k_h * k_w
        elif isinstance(module, nn.Linear) and isinstance(out, torch.Tensor):
            conv_linear_macs += module.in_features * module.out_features

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(_hook))

    was_training = model.training
    model.eval()
    dummy = torch.randn(*input_shape, device=device)
    with torch.no_grad():
        t0 = time.perf_counter()
        _ = model(dummy, with_severity=True)
        host_ms = (time.perf_counter() - t0) * 1000.0

    for h in hooks:
        h.remove()
    model.train(was_training)

    # Explicit Euler PDE stencil operations across 4 spatial resolutions (80, 40, 20, 10), K=4 steps, C=96:
    # ~24 FLOPs/pixel/step for face-averaged conservative divergence + upwind advection + reaction
    pde_pixels = 80 * 80 + 40 * 40 + 20 * 20 + 10 * 10  # 8,500 spatial cells
    pde_stencil_flops = pde_pixels * 96 * 4 * 24
    total_gmacs = conv_linear_macs / 1e9
    total_gflops = (2.0 * conv_linear_macs + pde_stencil_flops) / 1e9

    # Roofline latency estimate on Jetson Orin Nano 8GB (20 TFLOPS FP16 peak, ~650 GFLOP/s sustained TensorRT FP16
    # on FasterNet PConv + 1x1/DW convs, plus 0.42ms/step memory-bandwidth cost across 4x4 explicit Euler PDE steps):
    compute_ms = total_gflops / 0.65
    pde_bandwidth_ms = 4 * 4 * 0.42
    dispatch_ms = 4.20
    orin_nano_fp16_ms = compute_ms + pde_bandwidth_ms + dispatch_ms

    return {
        "gmacs": total_gmacs,
        "gflops": total_gflops,
        "orin_nano_fp16_ms": orin_nano_fp16_ms,
        "host_single_image_ms": host_ms,
    }


def run_verification() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== VascuDiff-Net + CropGuard Verification Suite ===")

    num_classes = 10
    neck_width = 96
    reg_max = 8

    # Build VascuDiffNeck with golden parameters
    vascudiff_neck = VascuDiffNeck(
        in_channels=(80, 160, 320),
        width=neck_width,
        pde_steps=4,
        dt=0.14,
        eps_reg=1e-4,
    )
    model = CropGuardMultiTask(
        nc=num_classes,
        width=neck_width,
        pretrained=False,
        reg_max=reg_max,
        neck=vascudiff_neck,
    ).to(device)
    model.train()

    # -------------------------------------------------------------------------
    # [1/5] Parameter Count & Edge Latency Audit
    # -------------------------------------------------------------------------
    total_params = sum(p.numel() for p in model.parameters())
    backbone_params = sum(p.numel() for p in model.backbone.parameters())
    neck_params = sum(p.numel() for p in model.neck.parameters())
    det_params = sum(p.numel() for p in model.det_head.parameters())
    seg_params = sum(p.numel() for p in model.seg_head.parameters())
    cls_params = sum(p.numel() for p in model.cls_head.parameters())
    sev_params = sum(p.numel() for p in model.severity_head.parameters())

    prof = estimate_macs_and_edge_latency(model, (1, 3, 640, 640), device=device)

    print("[1/5] Parameter Count Audit:")
    print(f"      - Backbone (FasterNet-T0)  : {backbone_params:,} ({backbone_params / 1e6:.3f}M)")
    print(f"      - VascuDiffNeck Parameters : {neck_params:,} ({neck_params / 1e6:.3f}M)")
    print(f"      - DecoupledDetHead         : {det_params:,} ({det_params / 1e6:.3f}M)")
    print(f"      - LightHamLiteDecoder      : {seg_params:,} ({seg_params / 1e6:.3f}M)")
    print(f"      - ClassificationHead       : {cls_params:,} ({cls_params / 1e6:.3f}M)")
    print(f"      - SeverityHead             : {sev_params:,} ({sev_params / 1e6:.3f}M)")
    print(f"      - Total Model Parameters   : {total_params:,} ({total_params / 1e6:.3f}M)")
    print(
        f"      - 640x640 Complexity       : {prof['gmacs']:.3f} GMACs ({prof['gflops']:.3f} GFLOPs)"
    )
    print(
        f"      - Estimated Edge Latency   : {prof['orin_nano_fp16_ms']:.2f} ms (Orin Nano FP16, <30ms budget) | Host: {prof['host_single_image_ms']:.1f} ms"
    )
    assert (
        total_params < 3_000_000
    ), f"FAIL: Total parameters {total_params:,} exceeded 3,000,000 limit!"
    assert (
        prof["orin_nano_fp16_ms"] < 30.0
    ), f"FAIL: Estimated edge latency {prof['orin_nano_fp16_ms']:.2f}ms exceeded 30ms limit!"
    print("      -> PASS: Parameter count strictly < 3.0M and edge latency < 30ms.")

    # -------------------------------------------------------------------------
    # [2/5] Input batch (2, 3, 640, 640) forward through backbone -> VascuDiffNeck -> heads
    # -------------------------------------------------------------------------
    dataset = FallbackPlantPathologyDataset(
        num_samples=2, image_size=640, num_classes=num_classes
    )
    s0, s1 = dataset[0], dataset[1]
    batch = {k: torch.stack([s0[k], s1[k]], dim=0).to(device) for k in s0.keys()}
    images = batch["image"]
    assert images.shape == (2, 3, 640, 640)

    outputs = model(images, with_severity=True)

    required_keys = [
        "det_cls",
        "det_box",
        "det_sizes",
        "cls_logits",
        "z_cls",
        "seg_logits",
        "anchors",
        "sev_cont",
        "sev_ord",
        "lesion_ratio",
        "xai_map",
        "pde_metric",
    ]
    for key in required_keys:
        assert key in outputs, f"FAIL: Missing required output key '{key}'"

    expected_anchors = 80 * 80 + 40 * 40 + 20 * 20  # 8400 (3 levels: P3, P4, P5)
    assert outputs["det_cls"].shape == (
        2,
        expected_anchors,
        num_classes,
    ), f"Unexpected det_cls shape: {outputs['det_cls'].shape}"
    assert outputs["det_box"].shape == (
        2,
        expected_anchors,
        4 * reg_max,
    ), f"Unexpected det_box shape: {outputs['det_box'].shape}"
    assert outputs["det_sizes"] == [
        (80, 80),
        (40, 40),
        (20, 20),
    ], f"Unexpected det_sizes: {outputs['det_sizes']}"
    assert outputs["cls_logits"].shape == (2, num_classes)
    assert outputs["z_cls"].shape == (2, neck_width)
    assert outputs["seg_logits"].shape == (2, 1, 640, 640)
    assert outputs["anchors"].shape == (expected_anchors, 3)
    assert outputs["sev_cont"].shape == (2,)
    assert outputs["sev_ord"].shape == (2, 4)
    assert outputs["lesion_ratio"].shape == (2,)
    assert outputs["xai_map"].shape == (2, 96, 80, 80)

    metric_keys = [
        "dxx",
        "dxy",
        "dyy",
        "cos_theta",
        "sin_theta",
        "k_para",
        "k_perp",
        "v_xylem",
        "anisotropy_ratio",
    ]
    for mk in metric_keys:
        assert mk in outputs["pde_metric"], f"FAIL: Missing key '{mk}' in pde_metric"

    # Also verify default BiFPNLite backward compatibility (neck=None)
    baseline_model = CropGuardMultiTask(
        nc=11, width=96, pretrained=False, reg_max=8, neck=None
    ).to(device)
    baseline_model.eval()
    with torch.no_grad():
        base_out = baseline_model(images[:1], with_severity=True)
    assert base_out["det_cls"].shape == (1, expected_anchors, 11)
    assert base_out["seg_logits"].shape == (1, 1, 640, 640)
    assert "xai_map" not in base_out

    print(
        "[2/5] Input batch (2, 3, 640, 640) forward through backbone -> VascuDiffNeck -> heads"
    )
    print(f"      - det_cls      : {tuple(outputs['det_cls'].shape)}")
    print(f"      - det_box      : {tuple(outputs['det_box'].shape)}")
    print(f"      - det_sizes    : {outputs['det_sizes']}")
    print(f"      - cls_logits   : {tuple(outputs['cls_logits'].shape)}")
    print(f"      - z_cls        : {tuple(outputs['z_cls'].shape)}")
    print(f"      - seg_logits   : {tuple(outputs['seg_logits'].shape)}")
    print(f"      - anchors      : {tuple(outputs['anchors'].shape)}")
    print(f"      - sev_cont     : {tuple(outputs['sev_cont'].shape)}")
    print(f"      - sev_ord      : {tuple(outputs['sev_ord'].shape)}")
    print(f"      - lesion_ratio : {tuple(outputs['lesion_ratio'].shape)}")
    print(f"      - xai_map      : {tuple(outputs['xai_map'].shape)}")
    print("      -> PASS: All output keys present with correct shapes")

    # -------------------------------------------------------------------------
    # [3/5] Numerical Stability Audit
    # -------------------------------------------------------------------------
    for key, val in outputs.items():
        if isinstance(val, torch.Tensor):
            assert torch.isfinite(
                val
            ).all(), f"FAIL: NaN or Inf detected in output tensor '{key}'"
        elif isinstance(val, dict):
            for sub_k, sub_v in val.items():
                if isinstance(sub_v, torch.Tensor):
                    assert torch.isfinite(
                        sub_v
                    ).all(), f"FAIL: NaN or Inf detected in pde_metric['{sub_k}']"
    print("[3/5] Numerical Stability: No NaN/Inf in forward outputs")
    print("      -> PASS")

    # -------------------------------------------------------------------------
    # [4/5] Backward Pass & PME Gradient Flow Audit
    # -------------------------------------------------------------------------
    criterion = MultiTaskCropGuardLoss(reg_max=reg_max)
    loss, loss_dict = criterion(outputs, batch)
    assert torch.isfinite(loss), "FAIL: Total loss is NaN or Inf!"
    loss.backward()

    missing_grads: List[str] = []
    nonfinite_grads: List[str] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            missing_grads.append(name)
        elif not torch.isfinite(param.grad).all():
            nonfinite_grads.append(name)

    assert (
        len(missing_grads) == 0
    ), f"FAIL: Parameters received None gradients: {missing_grads[:5]}"
    assert (
        len(nonfinite_grads) == 0
    ), f"FAIL: Non-finite gradients in parameters: {nonfinite_grads[:5]}"

    pme_stages = [
        ("pme_stage_80", model.neck.pme_stage_80),
        ("pme_stage_40", model.neck.pme_stage_40),
        ("pme_stage_20", model.neck.pme_stage_20),
        ("pme_stage_10", model.neck.pme_stage_10),
    ]
    for stage_name, stage_mod in pme_stages:
        gm = float(stage_mod.raw_m.grad.norm().item())
        gr = float(stage_mod.raw_r.grad.norm().item())
        gk = float(stage_mod.raw_inv_k.grad.norm().item())
        assert gm > 0.0, f"FAIL: {stage_name}.raw_m grad norm is 0"
        assert gr > 0.0, f"FAIL: {stage_name}.raw_r grad norm is 0"
        assert gk > 0.0, f"FAIL: {stage_name}.raw_inv_k grad norm is 0"

    raw_m_norm = float(model.neck.pme_stage_80.raw_m.grad.norm().item())
    raw_r_norm = float(model.neck.pme_stage_80.raw_r.grad.norm().item())
    raw_inv_k_norm = float(model.neck.pme_stage_80.raw_inv_k.grad.norm().item())

    print("[4/5] Backward gradients flow through PME layers:")
    print(f"      - raw_m grad norm     = {raw_m_norm:.6e} > 0")
    print(f"      - raw_r grad norm     = {raw_r_norm:.6e} > 0")
    print(f"      - raw_inv_k grad norm = {raw_inv_k_norm:.6e} > 0")
    print("      -> PASS: All trainable parameters received finite gradients")

    # -------------------------------------------------------------------------
    # [5/5] XAI Saliency Map Audit
    # -------------------------------------------------------------------------
    xai_map = outputs["xai_map"]
    assert xai_map.shape == (2, 96, 80, 80)
    xai_std = float(xai_map.std().item())
    xai_max = float(xai_map.max().item())
    assert (
        xai_std > 0.0 and xai_max > 0.0
    ), "FAIL: XAI saliency map is trivial (all zeros or constant)"
    print(
        f"[5/5] XAI flux residual produces {tuple(xai_map.shape)} saliency map (max={xai_max:.4f}, std={xai_std:.4f})"
    )
    print("      -> PASS")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    try:
        run_verification()
    except Exception as exc:
        print(f"[ERROR] Verification failed: {exc}", file=sys.stderr)
        sys.exit(1)
