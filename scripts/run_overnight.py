#!/usr/bin/env python3
"""
Overnight 主控脚本 — 串联所有剩余实验，按依赖顺序执行。

顺序:
  1. Winner vs New Candidate (Winner-First) — 全量回测, 保存交易日志
  2. Run Bootstrap CI on fresh trade log
  3. Run Monthly P&L report on fresh equity curve
  4. 1D Sensitivity scans: winner_max_pct, d10_winner, d20_upgrade
  5. Print final summary of all results

注意: Rolling WF 独立运行 (有自己的脚本和数据流)

用法:
  python scripts/run_overnight.py
"""

import sys, io, json, time, subprocess
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent.parent
SCRIPTS = ROOT / "scripts"


def run_step(name, cmd, timeout=3600):
    """Run a step, print progress, return success"""
    print(f"\n{'='*70}")
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] START: {name}")
    print(f"  CMD: {cmd}")
    print(f"{'='*70}")
    t0 = time.time()
    try:
        result = subprocess.run(cmd, shell=True, cwd=str(ROOT),
                                capture_output=True, text=True, timeout=timeout,
                                encoding='utf-8', errors='replace')
        elapsed = time.time() - t0
        # Print last 40 lines of output
        lines = result.stdout.split('\n')
        for line in lines[-40:]:
            print(line)
        if result.returncode != 0:
            print(f"  STDERR: {result.stderr[-500:]}")
            print(f"  [{datetime.now().strftime('%H:%M:%S')}] FAIL: {name} (exit={result.returncode}, {elapsed:.0f}s)")
            return False
        print(f"  [{datetime.now().strftime('%H:%M:%S')}] DONE: {name} ({elapsed:.0f}s)")
        return True
    except subprocess.TimeoutExpired:
        print(f"  [{datetime.now().strftime('%H:%M:%S')}] TIMEOUT: {name}")
        return False


def main():
    print("=" * 70)
    print("  OVERNIGHT EXPERIMENT PIPELINE")
    print(f"  Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    results = {}

    # ═══════════════════════════════════════════════
    # Step 1: Winner vs New Candidate (Winner-First mode)
    # ═══════════════════════════════════════════════
    ok = run_step(
        "Winner-First: Full SM + winner_first allocation",
        f"python {SCRIPTS / 'run_portfolio_replay.py'} --winner-mode --fixed-positions 15 "
        f"--winner-multiplier 1.5 --winner-max-pct 0.15 --state-machine "
        f"--winner-first --save-trades",
        timeout=3600
    )
    results["winner_first"] = "PASS" if ok else "FAIL"

    # ═══════════════════════════════════════════════
    # Step 2: Baseline comparison (without winner-first, for reference)
    # ═══════════════════════════════════════════════
    ok = run_step(
        "Baseline: Full SM (no winner-first, for comparison)",
        f"python {SCRIPTS / 'run_portfolio_replay.py'} --winner-mode --fixed-positions 15 "
        f"--winner-multiplier 1.5 --winner-max-pct 0.15 --state-machine "
        f"--save-trades",
        timeout=3600
    )
    results["baseline_sm"] = "PASS" if ok else "FAIL"

    # ═══════════════════════════════════════════════
    # Step 3: Bootstrap CI
    # ═══════════════════════════════════════════════
    ok = run_step(
        "Bootstrap CI (on fresh trade log)",
        f"python {SCRIPTS / 'run_bootstrap_ci.py'}",
        timeout=300
    )
    results["bootstrap"] = "PASS" if ok else "FAIL"

    # ═══════════════════════════════════════════════
    # Step 4: Monthly P&L
    # ═══════════════════════════════════════════════
    ok = run_step(
        "Monthly P&L Report",
        f"python {SCRIPTS / 'run_monthly_report.py'}",
        timeout=300
    )
    results["monthly"] = "PASS" if ok else "FAIL"

    # ═══════════════════════════════════════════════
    # Step 5: 1D Sensitivity Scans (on short 2024-2025 window)
    # ═══════════════════════════════════════════════
    for param in ["winner_max_pct", "d10_winner", "d20_upgrade"]:
        ok = run_step(
            f"Sensitivity: {param}",
            f"python {SCRIPTS / 'run_sensitivity_1d.py'} --param {param}",
            timeout=3600
        )
        results[f"sensitivity_{param}"] = "PASS" if ok else "FAIL"

    # ═══════════════════════════════════════════════
    # Final Summary
    # ═══════════════════════════════════════════════
    print("\n")
    print("=" * 70)
    print("  OVERNIGHT PIPELINE COMPLETE")
    print(f"  End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    for step, status in results.items():
        icon = "✅" if status == "PASS" else "❌"
        print(f"  {icon} {step}: {status}")
    print("=" * 70)

    # Save pipeline results
    out_path = ROOT / "output" / "overnight_results.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({"results": results, "completed_at": str(datetime.now())}, f, indent=2)
    print(f"  Results saved: {out_path}")


if __name__ == "__main__":
    main()
