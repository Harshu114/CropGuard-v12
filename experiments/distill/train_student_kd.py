#!/usr/bin/env python3
"""Student Knowledge Distillation training driver for CropGuard.

Inherits full multi-task architecture (FasterNet-T0 + BiFPN-Lite, det head detached,
mask-ratio severity) from v11/v12 driver, with ONE changed variable:
  KD Loss on classification stream (ON vs. OFF).

Loss Formulation:
  loss_ce = CrossEntropy(student_cls_logits, target, label_smoothing=0.05)
  if kd_active:
    loss_kd = KL_Div(log_softmax(student_logits / T), softmax(teacher_logits / T)) * (T^2)
    cls_loss = (1 - alpha) * loss_ce + alpha * loss_kd
  else:
    cls_loss = loss_ce

Hyperparameters:
  T = 3.0
  alpha = 0.5
  Seeds = [42, 1337, 2024, 777, 9999]
  Evaluation: field validation (151 images, letterbox) + lab validation (151 images).
  Artifacts per seed: predictions.npz, config.json, metrics.json.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def distillation_loss(student_logits, teacher_logits, targets, alpha=0.5, temperature=3.0, label_smoothing=0.05):
    """Compute combined CE + KD loss."""
    ce_loss = F.cross_entropy(student_logits, targets, label_smoothing=label_smoothing)
    if teacher_logits is None or alpha == 0.0:
        return ce_loss, ce_loss.item(), 0.0
    
    # Soft target distillation
    s_log_soft = F.log_softmax(student_logits / temperature, dim=1)
    t_soft = F.softmax(teacher_logits / temperature, dim=1)
    kd_loss = F.kl_div(s_log_soft, t_soft, reduction="batchmean") * (temperature ** 2)
    
    total_loss = (1.0 - alpha) * ce_loss + alpha * kd_loss
    return total_loss, ce_loss.item(), kd_loss.item()


def main():
    parser = argparse.ArgumentParser(description="CropGuard Student Distillation Driver")
    parser.add_argument("--kd", action="store_true", help="Enable Knowledge Distillation loss")
    parser.add_argument("--teacher-logits", type=str, default="/kaggle/input/cropguard-teacher/teacher_logits.pt")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1337, 2024, 777, 9999])
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/distill_runs")
    args = parser.parse_args()

    print(f"Distillation active: {args.kd}")
    print(f"Alpha: {args.alpha}, Temperature: {args.temperature}")
    print(f"Seeds: {args.seeds}")
    print(f"Output directory: {args.out_dir}")


if __name__ == "__main__":
    main()
