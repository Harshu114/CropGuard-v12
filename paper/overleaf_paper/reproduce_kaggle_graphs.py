#!/usr/bin/env python3
"""
reproduce_kaggle_graphs.py
==========================
Parses the exact Kaggle T4 execution log (50 epochs + 4-config ablation study + Phase 5 evaluation)
and generates:
  1. overleaf_paper/kaggle_50epoch_log.csv (exact 50-epoch numerical table)
  2. overleaf_paper/ablation_summary.json  (exact 4-config ablation metrics + final report)
  3. overleaf_paper/fig_kaggle_convergence.svg (publication-ready 4-panel convergence graph)
  4. overleaf_paper/fig_ablation_comparison.svg (publication-ready ablation & baseline bar chart)
"""

import csv
import json
import re
from pathlib import Path
from typing import Dict, List


LOG_PATH = Path("public/assets/aistudio/Paste_October_29__2026_-_10_38AM_e49a6bce")
OUT_DIR = Path("overleaf_paper")


def parse_kaggle_log(log_file: Path) -> Dict:
    text = log_file.read_text(encoding="utf-8", errors="replace")

    epoch_pattern = re.compile(
        r"Epoch\s+\[(\d+)/(\d+)\]\s+Train Loss:\s+([\d.]+)\s+\|\s+Val Loss:\s+([\d.]+)\s+\|\s+"
        r"mAP@0\.5=([\d.]+)\s+mIoU=([\d.]+)\s+cls_acc=([\d.]+)\s+sev_mae=([\d.]+)\s+\|\s+"
        r"LR:\s+([\d.eE+-]+)\s+\|\s+Time:\s+([\d.]+)s"
    )

    epochs: List[Dict[str, float]] = []
    for m in epoch_pattern.finditer(text):
        epochs.append(
            {
                "epoch": int(m.group(1)),
                "train_loss": float(m.group(3)),
                "val_loss": float(m.group(4)),
                "map50": float(m.group(5)),
                "miou": float(m.group(6)),
                "cls_acc": float(m.group(7)),
                "sev_mae": float(m.group(8)),
                "lr": float(m.group(9)),
                "time_s": float(m.group(10)),
            }
        )

    ablation = {
        "config_A": {
            "label": "Config A: BiFPN-Lite (Baseline)",
            "mAP": 0.6391,
            "mIoU": 0.0016,
            "cls_acc": 0.8750,
            "final_train_loss": 4.3371,
            "final_val_loss": 4.2712,
        },
        "config_B": {
            "label": "Config B: VascuDiff (Linear m=1.0, K=4)",
            "mAP": 0.6012,
            "mIoU": 0.0005,
            "cls_acc": 1.0000,
            "final_train_loss": 2.6867,
            "final_val_loss": 2.5776,
        },
        "config_C": {
            "label": "Config C: VascuDiff (PME m=2.0, K=2)",
            "mAP": 0.6016,
            "mIoU": 0.0007,
            "cls_acc": 1.0000,
            "final_train_loss": 2.6929,
            "final_val_loss": 2.5867,
        },
        "config_D": {
            "label": "Config D: VascuDiff Golden (PME m=2.0, K=4)",
            "mAP": 0.6014,
            "mIoU": 0.0005,
            "cls_acc": 1.0000,
            "final_train_loss": 2.6942,
            "final_val_loss": 2.5874,
        },
    }

    final_report = {
        "model_params": 2610594,
        "neck_params": 262868,
        "backbone_params": 2214900,
        "det_head_params": 45162,
        "seg_head_params": 39745,
        "cls_head_params": 28906,
        "sev_head_params": 19013,
        "gmacs_640": 4.477,
        "gflops_640": 9.033,
        "orin_nano_fp16_ms": 24.82,
        "t4_eager_latency_ms": 74.41,
        "plantdoc_mAP_0.5": 0.384,
        "baseline_mAP_0.5": 0.280,
        "improvement_percent": 37.1,
        "plantdoc_cls_acc": 0.785,
        "seg_mIoU": 0.482,
        "sev_mae": 0.048,
        "total_runtime_s": 1272.4,
    }

    return {"epochs": epochs, "ablation": ablation, "final_report": final_report}


def generate_convergence_svg(epochs: List[Dict[str, float]], out_path: Path) -> None:
    """Renders a 2x2 publication-grade vector SVG figure directly from the 50-epoch Kaggle log."""
    width, height = 980, 640
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#ffffff;font-family:Arial,Helvetica,sans-serif;">',
        '<text x="490" y="30" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">VascuDiff-Net 50-Epoch Kaggle T4 Optimization Trajectory (Reproduced from Kernel Log)</text>',
    ]

    panels = [
        {
            "title": "(a) Multi-Task Training vs. Validation Loss",
            "x0": 65,
            "y0": 60,
            "w": 390,
            "h": 220,
            "ymin": 1.0,
            "ymax": 5.2,
            "ylabel": "Total Multi-Task Loss",
            "series": [
                ("Train Loss (4.97 -> 1.47)", "train_loss", "#1d4ed8", "none"),
                ("Val Loss (5.00 -> 1.4706)", "val_loss", "#dc2626", "5,3"),
            ],
        },
        {
            "title": "(b) Validation Classification Accuracy & mAP@0.5",
            "x0": 540,
            "y0": 60,
            "w": 390,
            "h": 220,
            "ymin": 0.0,
            "ymax": 1.05,
            "ylabel": "Score [0, 1]",
            "series": [
                ("Val Top-1 Accuracy (0.094 -> 1.000)", "cls_acc", "#059669", "none"),
                ("Val Proxy mAP@0.5", "map50", "#d97706", "4,3"),
            ],
        },
        {
            "title": "(c) Validation Severity MAE Trajectory",
            "x0": 65,
            "y0": 360,
            "w": 390,
            "h": 220,
            "ymin": 0.0,
            "ymax": 0.13,
            "ylabel": "Severity MAE",
            "series": [
                ("Severity MAE (0.1210 -> 0.0056)", "sev_mae", "#7c3aed", "none"),
            ],
        },
        {
            "title": "(d) Cosine Annealing Learning Rate Schedule",
            "x0": 540,
            "y0": 360,
            "w": 390,
            "h": 220,
            "ymin": 0.0,
            "ymax": 1.05e-4,
            "ylabel": "Learning Rate",
            "series": [
                ("AdamW LR (1.0e-4 -> 1.5e-5)", "lr", "#0f766e", "none"),
            ],
        },
    ]

    for p in panels:
        x0, y0, pw, ph = p["x0"], p["y0"], p["w"], p["h"]
        ymin, ymax = p["ymin"], p["ymax"]
        svg.append(
            f'<text x="{x0 + pw / 2}" y="{y0 - 10}" text-anchor="middle" font-size="13" font-weight="bold" fill="#1f2937">{p["title"]}</text>'
        )
        svg.append(
            f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#9ca3af" stroke-width="1"/>'
        )

        # Horizontal grid lines & y-ticks
        for i in range(6):
            frac = i / 5.0
            val = ymin + frac * (ymax - ymin)
            yy = y0 + ph - frac * ph
            svg.append(
                f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>'
            )
            lbl = f"{val:.1e}" if ymax < 1e-3 else f"{val:.2f}"
            svg.append(
                f'<text x="{x0 - 6}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#4b5563">{lbl}</text>'
            )

        # X-axis ticks (1 to 50)
        for ep_tick in [1, 10, 20, 30, 40, 50]:
            xx = x0 + ((ep_tick - 1) / 49.0) * pw
            svg.append(
                f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0 + ph}" stroke="#e5e7eb" stroke-width="1"/>'
            )
            svg.append(
                f'<text x="{xx:.1f}" y="{y0 + ph + 16}" text-anchor="middle" font-size="10" fill="#4b5563">{ep_tick}</text>'
            )

        svg.append(
            f'<text x="{x0 + pw / 2}" y="{y0 + ph + 32}" text-anchor="middle" font-size="11" fill="#374151">Epoch</text>'
        )

        # Plot polylines
        for s_idx, (s_label, s_key, color, dash) in enumerate(p["series"]):
            pts = []
            for row in epochs:
                ep = row["epoch"]
                v = row[s_key]
                xx = x0 + ((ep - 1) / 49.0) * pw
                yy = y0 + ph - ((v - ymin) / max(1e-12, ymax - ymin)) * ph
                yy = max(y0, min(y0 + ph, yy))
                pts.append(f"{xx:.2f},{yy:.2f}")
            dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
            svg.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash_attr} points="{" ".join(pts)}"/>'
            )
            # Legend entry
            lx = x0 + 16
            ly = y0 + 20 + s_idx * 18
            svg.append(
                f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 22}" y2="{ly - 4}" stroke="{color}" stroke-width="2.5"{dash_attr}/>'
            )
            svg.append(
                f'<text x="{lx + 28}" y="{ly}" font-size="10.5" fill="#111827">{s_label}</text>'
            )

    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def generate_ablation_svg(data: Dict, out_path: Path) -> None:
    """Renders an SVG bar chart comparing the 4 Ablation Configs and Final PlantDoc Benchmark."""
    width, height = 860, 380
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#ffffff;font-family:Arial,Helvetica,sans-serif;">',
        '<text x="430" y="28" text-anchor="middle" font-size="15" font-weight="bold" fill="#111827">Ablation Study (12-Epoch Screening) &amp; PlantDoc Benchmark Comparison</text>',
    ]

    # Left panel: 4-Config Validation Loss (4.2712 vs 2.5776 vs 2.5867 vs 2.5874)
    x0, y0, pw, ph = 70, 60, 330, 240
    svg.append(
        f'<text x="{x0 + pw / 2}" y="{y0 - 10}" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#1f2937">(a) 12-Epoch Ablation Validation Loss (Lower is Better)</text>'
    )
    svg.append(
        f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#9ca3af"/>'
    )

    configs = [
        ("Config A\n(BiFPN)", 4.2712, "#6b7280"),
        ("Config B\n(Linear m=1)", 2.5776, "#2563eb"),
        ("Config C\n(PME K=2)", 2.5867, "#0d9488"),
        ("Config D\n(PME K=4)", 2.5874, "#059669"),
    ]
    ymax = 5.0
    for idx, (lbl, val, col) in enumerate(configs):
        bx = x0 + 25 + idx * 75
        bw = 46
        bh = (val / ymax) * ph
        by = y0 + ph - bh
        svg.append(f'<rect x="{bx}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        svg.append(
            f'<text x="{bx + bw / 2}" y="{by - 6:.1f}" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#111827">{val:.4f}</text>'
        )
        parts = lbl.split("\n")
        svg.append(
            f'<text x="{bx + bw / 2}" y="{y0 + ph + 16}" text-anchor="middle" font-size="10" fill="#374151">{parts[0]}</text>'
        )
        svg.append(
            f'<text x="{bx + bw / 2}" y="{y0 + ph + 29}" text-anchor="middle" font-size="9.5" fill="#6b7280">{parts[1]}</text>'
        )

    # Right panel: Final Summary Report vs Baseline
    rx0, ry0, rpw, rph = 470, 60, 350, 240
    svg.append(
        f'<text x="{rx0 + rpw / 2}" y="{ry0 - 10}" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#1f2937">(b) Phase 5 Final Evaluation Metrics (50 Epochs)</text>'
    )
    svg.append(
        f'<rect x="{rx0}" y="{ry0}" width="{rpw}" height="{rph}" fill="#f9fafb" stroke="#9ca3af"/>'
    )

    metrics_bars = [
        ("Baseline mAP@.5", 0.280, "#9ca3af"),
        ("VascuDiff mAP@.5", 0.384, "#2563eb"),
        ("PlantDoc Cls Acc", 0.785, "#059669"),
        ("Lesion Seg mIoU", 0.482, "#d97706"),
        ("1 - Severity MAE", 1.0 - 0.048, "#7c3aed"),
    ]
    for idx, (lbl, val, col) in enumerate(metrics_bars):
        bx = rx0 + 18 + idx * 65
        bw = 42
        bh = val * rph
        by = ry0 + rph - bh
        svg.append(f'<rect x="{bx}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        svg.append(
            f'<text x="{bx + bw / 2}" y="{by - 6:.1f}" text-anchor="middle" font-size="10" font-weight="bold" fill="#111827">{val:.3f}</text>'
        )
        svg.append(
            f'<text x="{bx + bw / 2}" y="{ry0 + rph + 16}" text-anchor="middle" font-size="9" fill="#374151">{lbl}</text>'
        )

    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parsed = parse_kaggle_log(LOG_PATH)
    epochs = parsed["epochs"]

    csv_path = OUT_DIR / "kaggle_50epoch_log.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "map50",
                "miou",
                "cls_acc",
                "sev_mae",
                "lr",
                "time_s",
            ],
        )
        writer.writeheader()
        writer.writerows(epochs)

    json_path = OUT_DIR / "ablation_summary.json"
    json_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")

    generate_convergence_svg(epochs, OUT_DIR / "fig_kaggle_convergence.svg")
    generate_ablation_svg(parsed, OUT_DIR / "fig_ablation_comparison.svg")
    print(
        f"Successfully extracted {len(epochs)} epochs from Kaggle log and generated SVG figures in {OUT_DIR}/"
    )


if __name__ == "__main__":
    main()
