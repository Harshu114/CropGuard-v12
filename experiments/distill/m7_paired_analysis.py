#!/usr/bin/env python3
"""
experiments/distill/m7_paired_analysis.py
Milestone M7: Paired Statistical Analysis and Formal Accept/Reject Evaluation.

Pre-Registered Acceptance Criteria (experiments/distill/prereg.md Section 4):
1. Meaningful Gain: Mean paired delta >= +0.020 (+2.0 percentage points in macro-F1).
2. Seed Consistency: At least 4 of 5 seeds exhibit positive gain (Delta_s > 0).
3. Bounded Downside: No single seed experiences degradation > 0.020 (min Delta_s >= -0.020).
"""

import os
import sys
import json
import argparse
import subprocess
import numpy as np

SEEDS = [42, 1337, 2024, 777, 9999]
REPO_ROOT = "/home/logichub/HarshalPrivate/Projects/collegeProjects/CropGuard/01_LIVE/CropGuard_Final"
DEFAULT_RESULTS_DIR = os.path.join(REPO_ROOT, "experiments/distill/results")
RESULT_MD = os.path.join(REPO_ROOT, "experiments/distill/RESULT.md")

def download_outputs(results_dir):
    os.makedirs(results_dir, exist_ok=True)
    baseline_dir = os.path.join(results_dir, "baseline")
    kd_dir = os.path.join(results_dir, "kd")
    os.makedirs(baseline_dir, exist_ok=True)
    os.makedirs(kd_dir, exist_ok=True)
    
    print("Downloading baseline output...")
    subprocess.run(["kaggle", "kernels", "output", "harshalnandeshwar/cropguard-kd-student-baseline", "-p", baseline_dir], check=False)
    print("Downloading KD output...")
    subprocess.run(["kaggle", "kernels", "output", "harshalnandeshwar/cropguard-kd-student", "-p", kd_dir], check=False)

def find_seed_metrics(base_dir, seed):
    # Search recursively for seed_{seed}/metrics.json
    for root, dirs, files in os.walk(base_dir):
        if f"seed_{seed}" in root and "metrics.json" in files:
            with open(os.path.join(root, "metrics.json")) as f:
                return json.load(f)
    # Check if a summary.json exists
    summary_file = os.path.join(base_dir, "summary.json")
    if not os.path.exists(summary_file):
        summary_file = os.path.join(base_dir, "baseline_summary.json")
    if not os.path.exists(summary_file):
        summary_file = os.path.join(base_dir, "kd_summary.json")
    if os.path.exists(summary_file):
        with open(summary_file) as f:
            data = json.load(f)
            # data could be list or dict
            items = data.get("seeds", []) if isinstance(data, dict) else data
            for item in items:
                if item.get("seed") == seed and "metrics" in item:
                    return item["metrics"]
    return None

def paired_bootstrap_ci(deltas, n_boot=10000, alpha=0.05, seed=42):
    rng = np.random.RandomState(seed)
    boot_means = []
    n = len(deltas)
    for _ in range(n_boot):
        sample = rng.choice(deltas, size=n, replace=True)
        boot_means.append(np.mean(sample))
    lower = np.percentile(boot_means, 100 * (alpha / 2))
    upper = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return lower, upper

def main():
    parser = argparse.ArgumentParser(description="M7 Paired Statistical Analysis")
    parser.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--download", action="store_true", help="Download outputs from Kaggle first")
    args = parser.parse_args()

    if args.download or not os.path.exists(args.results_dir):
        download_outputs(args.results_dir)

    baseline_dir = os.path.join(args.results_dir, "baseline")
    kd_dir = os.path.join(args.results_dir, "kd")

    print(f"Analyzing seeds: {SEEDS}")
    print(f"Baseline directory: {baseline_dir}")
    print(f"KD directory: {kd_dir}")

    records = []
    missing = []

    for s in SEEDS:
        m_base = find_seed_metrics(baseline_dir, s)
        m_kd = find_seed_metrics(kd_dir, s)

        if m_base is None:
            missing.append(f"baseline seed {s}")
        if m_kd is None:
            missing.append(f"kd seed {s}")

        if m_base and m_kd:
            f1_base = m_base.get("field_val_macro_f1")
            acc_base = m_base.get("field_val_accuracy")
            f1_kd = m_kd.get("field_val_macro_f1")
            acc_kd = m_kd.get("field_val_accuracy")
            delta_f1 = f1_kd - f1_base
            delta_acc = acc_kd - acc_base
            records.append({
                "seed": s,
                "f1_base": f1_base,
                "acc_base": acc_base,
                "f1_kd": f1_kd,
                "acc_kd": acc_kd,
                "delta_f1": delta_f1,
                "delta_acc": delta_acc
            })

    if len(records) < len(SEEDS):
        verdict = "INCOMPLETE"
        print(f"\n[VERDICT: {verdict}] Only {len(records)}/{len(SEEDS)} seeds finished. Missing: {missing}")
        # Write incomplete result
        content = f"""# Track 1 Knowledge Distillation: Evaluation Result

**Date:** {subprocess.check_output(['date']).decode().strip()}  
**Verdict:** **INCOMPLETE, NO CLAIM**  
**Completed Seeds:** {len(records)} / {len(SEEDS)}  
**Missing Runs:** {', '.join(missing)}  

The pre-registered accept/reject rule cannot be applied until all 10 runs (5 baseline seeds + 5 KD seeds) complete. Sealed test sets remain strictly untouched.
"""
        with open(RESULT_MD, "w") as f:
            f.write(content)
        return

    # All 10 seeds present! Compute exact stats
    acc_bases = [r["acc_base"] for r in records]
    acc_kds = [r["acc_kd"] for r in records]
    f1_bases = [r["f1_base"] for r in records]
    f1_kds = [r["f1_kd"] for r in records]
    deltas = [r["delta_f1"] for r in records]

    mean_delta = float(np.mean(deltas))
    sd_delta = float(np.std(deltas, ddof=1))
    ci_lower, ci_upper = paired_bootstrap_ci(deltas)
    positive_seeds = sum(1 for d in deltas if d > 0)
    min_delta = float(np.min(deltas))

    # Evaluate Pre-Registered Criteria
    cond1 = mean_delta >= 0.020
    cond2 = positive_seeds >= 4
    cond3 = min_delta >= -0.020

    is_accept = cond1 and cond2 and cond3
    verdict = "ACCEPT" if is_accept else "REJECT"

    print("\n=======================================================")
    print(f"FORMAL DECISION VERDICT: {verdict}")
    print("=======================================================")
    print(f"Condition 1 (Mean Gain >= +0.020): {mean_delta:+.4f} -> {'PASS' if cond1 else 'FAIL'}")
    print(f"Condition 2 (Pos Seeds >= 4/5):     {positive_seeds}/5 -> {'PASS' if cond2 else 'FAIL'}")
    print(f"Condition 3 (Min Gain >= -0.020):  {min_delta:+.4f} -> {'PASS' if cond3 else 'FAIL'}")
    print(f"Sample SD (ddof=1):                 {sd_delta:.4f}")
    print(f"95% Paired Bootstrap CI:           [{ci_lower:+.4f}, {ci_upper:+.4f}]")

    # Generate RESULT.md
    lines = []
    lines.append("# Track 1 Knowledge Distillation: Evaluation Result\n")
    lines.append(f"**Execution Date:** {subprocess.check_output(['date']).decode().strip()}  ")
    lines.append(f"**Branch:** `paper-fixes`  ")
    lines.append(f"**Account:** `harshalnandeshwar`  ")
    lines.append(f"**Protocol:** Pre-Registered Paired 5-Seed Evaluation (`experiments/distill/prereg.md`)\n")
    lines.append("---\n")
    lines.append(f"## 1. Formal Decision Verdict: **{verdict}**\n")
    lines.append("| Pre-Registered Condition | Required Threshold | Empirical Value | Status |")
    lines.append("|---|---|---|---|")
    lines.append(f"| **1. Meaningful Gain** | $\\bar{{\\Delta}} \\ge +0.020$ | **{mean_delta:+.4f}** | **{'PASS' if cond1 else 'FAIL'}** |")
    lines.append(f"| **2. Seed Consistency** | $\\ge 4/5$ seeds $\\Delta_s > 0$ | **{positive_seeds} / 5** | **{'PASS' if cond2 else 'FAIL'}** |")
    lines.append(f"| **3. Bounded Downside** | $\\min_s \\Delta_s \\ge -0.020$ | **{min_delta:+.4f}** | **{'PASS' if cond3 else 'FAIL'}** |\n")
    lines.append(f"- **Sample Standard Deviation ($ddof=1$):** `{sd_delta:.4f}`")
    lines.append(f"- **95% Paired Bootstrap CI (10,000 resamples):** `[{ci_lower:+.4f}, {ci_upper:+.4f}]`\n")
    lines.append("---\n")
    lines.append("## 2. Per-Seed Paired Evidence Table (Held-Out Field Validation, 151 Images)\n")
    lines.append("| Seed | Baseline Acc | Baseline Macro-$F_1$ | KD Acc | KD Macro-$F_1$ | $\\Delta$ Macro-$F_1$ | Sign ($>0$) |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in records:
        sign_str = "YES" if r["delta_f1"] > 0 else "NO"
        lines.append(f"| **{r['seed']}** | {r['acc_base']:.4f} | {r['f1_base']:.4f} | {r['acc_kd']:.4f} | {r['f1_kd']:.4f} | **{r['delta_f1']:+.4f}** | {sign_str} |")
    lines.append(f"| **Mean** | {np.mean(acc_bases):.4f} | {np.mean(f1_bases):.4f} | {np.mean(acc_kds):.4f} | {np.mean(f1_kds):.4f} | **{mean_delta:+.4f}** | **{positive_seeds}/5** |\n")
    lines.append("---\n")
    lines.append("## 3. Downstream Execution Protocol\n")
    if is_accept:
        lines.append("As the pre-registered accept criteria have been formally satisfied:\n")
        lines.append("1. **Proceed to Milestone M8:** Upload the private test dataset `cropguard-plantdoc-test` and evaluate the sealed test sets (140 lab test, 79 field test) using `experiments/distill/evaluate_test.py`.")
        lines.append("2. **Paper Reporting:** Document the confirmed gain in `results/RESULTS_FOR_PAPER.md`.")
    else:
        lines.append("As one or more pre-registered accept criteria failed:\n")
        lines.append("1. **Sealed Test Set Embargo Enforced (Rule 3):** The sealed test sets (140 lab test, 79 field test) **MUST NOT BE EVALUATED OR TOUCHED**.")
        lines.append("2. **Zero Cherry-Picking:** The negative result is reported truthfully as a non-significant intervention in `results/RESULTS_FOR_PAPER.md` and `paper/main.tex`.")

    with open(RESULT_MD, "w") as f:
        f.write("\n".join(lines))
    print(f"\nWrote formal result document to {RESULT_MD}")

if __name__ == "__main__":
    main()
