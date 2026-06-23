#!/usr/bin/env python3
"""
Behavioral Health Check — detect policy instability from telemetry.

Reads the behavioral snapshot CSV and flags:
  1. OQ persistent poor (≥5 consecutive days < 0.45)
  2. Replacement spike (single day > 30% of candidates replaced)
  3. Blend drift (≥0.2 unidirectional over 10 days)
  4. Velocity oscillation (exposure_velocity flips sign ≥3 times in 10 days)
  5. Boundary creep (candidate_count diverge from allowed_exposure)

Observation only — does NOT trigger any policy changes.

Usage:
  python scripts/run_behavioral_check.py
  python scripts/run_behavioral_check.py --days 30
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, date

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import OUTPUT_DIR


def check_oq_poor(df, threshold=0.45, min_days=5):
    """Flag if OQ has been persistently poor."""
    if len(df) < min_days:
        return []
    recent = df.tail(min_days)
    if (recent["oq_score"] < threshold).all():
        return [{
            "type": "OQ_PERSISTENT_POOR",
            "severity": "warning",
            "message": f"OQ < {threshold:.0%} for {min_days} consecutive days "
                       f"(latest: {recent['oq_score'].iloc[-1]:.3f})",
            "suggestion": "Review deployment sizing. Do NOT auto-reduce exposure.",
        }]
    return []


def check_replacement_spike(df, threshold=0.30):
    """Flag if single-day replacement exceeds threshold."""
    if len(df) < 2:
        return []
    latest = df.iloc[-1]
    if latest["replacements"] > 0 and latest["candidate_count"] > 0:
        ratio = latest["replacements"] / latest["candidate_count"]
        if ratio > threshold:
            return [{
                "type": "REPLACEMENT_SPIKE",
                "severity": "warning",
                "message": f"Replaced {latest['replacements']}/{latest['candidate_count']} "
                           f"candidates ({ratio:.0%}) on {latest['date']}",
                "suggestion": "Check if regime blend changed sharply. "
                              "If drift < 0.1, suspect boundary oscillation.",
            }]
    return []


def check_blend_drift(df, window=10, threshold=0.20):
    """Flag if blend has drifted unidirectionally over window days."""
    if len(df) < window:
        return []
    recent = df.tail(window)
    blend_delta = recent["blend"].iloc[-1] - recent["blend"].iloc[0]
    if abs(blend_delta) > threshold:
        direction = "up (more trend-like)" if blend_delta > 0 else "down (more chaos-like)"
        return [{
            "type": "BLEND_DRIFT",
            "severity": "info",
            "message": f"Blend drifted {blend_delta:+.3f} {direction} "
                       f"over {window} days ({recent['blend'].iloc[0]:.3f} -> {recent['blend'].iloc[-1]:.3f})",
            "suggestion": "Expected if market genuinely shifted. "
                          "Flag only if OQ contradicts direction.",
        }]
    return []


def check_velocity_oscillation(df, window=10, max_flips=3):
    """Flag if exposure_velocity flips sign too often."""
    if len(df) < window:
        return []
    recent = df.tail(window)
    signs = np.sign(recent["velocity_modifier"].values)
    flips = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i-1] and signs[i] != 0)
    if flips >= max_flips:
        return [{
            "type": "VELOCITY_OSCILLATION",
            "severity": "warning",
            "message": f"Exposure velocity flipped sign {flips} times "
                       f"in {window} days — policy oscillation risk",
            "suggestion": "Check lifecycle field deltas for noise. "
                          "Consider increasing smoothing on drift.",
        }]
    return []


def check_boundary_creep(df, window=10):
    """Flag if candidate_count diverges from allowed_exposure trend."""
    if len(df) < window:
        return []
    recent = df.tail(window)
    c_count = recent["candidate_count"].values
    ae = recent["allowed_exposure"].values
    # Check if candidate count is moving opposite to exposure
    if len(c_count) >= 5:
        c_trend = np.polyfit(range(len(c_count)), c_count, 1)[0]
        ae_trend = np.polyfit(range(len(ae)), ae, 1)[0]
        if abs(c_trend) > 0.3 and abs(ae_trend) > 0.01:
            if np.sign(c_trend) != np.sign(ae_trend):
                return [{
                    "type": "BOUNDARY_CREEP",
                    "severity": "info",
                    "message": f"Candidate count trend ({c_trend:+.1f}/d) "
                               f"diverges from exposure trend ({ae_trend:+.3f}/d)",
                    "suggestion": "Policy inertia or exit morphing may be causing "
                                  "decoupling. Monitor — don't override.",
                }]
    return []


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30, help="Days of history to check")
    args = parser.parse_args()

    csv_path = OUTPUT_DIR / "telemetry" / "behavioral_snapshot.csv"
    if not csv_path.exists():
        print("No behavioral snapshot data yet.")
        print(f"Expected at: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print("Empty behavioral snapshot.")
        return

    df = df.tail(args.days)
    print()
    print("=" * 66)
    print("   Behavioral Health Check")
    print(f"   {len(df)} days of telemetry | {df['date'].iloc[0]} -> {df['date'].iloc[-1]}")
    print("=" * 66)

    # ── Quick stats ──
    print(f"\n  [Snapshot]")
    print(f"  OQ: {df['oq_score'].mean():.3f} mean, "
          f"{df['oq_score'].min():.3f} min, {df['oq_score'].max():.3f} max")
    print(f"  Replacements: {df['replacements'].mean():.1f}/d mean, "
          f"{df['replacements'].max():.0f} max")
    print(f"  Blend range: {df['blend'].min():.3f} -> {df['blend'].max():.3f}")
    print(f"  Candidates: {df['candidate_count'].mean():.0f} avg "
          f"({df['candidate_count'].min():.0f}-{df['candidate_count'].max():.0f})")

    # ── Run checks ──
    all_flags = []
    all_flags.extend(check_oq_poor(df))
    all_flags.extend(check_replacement_spike(df))
    all_flags.extend(check_blend_drift(df))
    all_flags.extend(check_velocity_oscillation(df))
    all_flags.extend(check_boundary_creep(df))

    # ── Trend overview ──
    print(f"\n  [Trend Overview (last {min(10, len(df))} days)]")
    recent10 = df.tail(10)
    if len(recent10) >= 5:
        oq_trend = "improving" if recent10["oq_score"].iloc[-1] > recent10["oq_score"].iloc[0] else "declining"
        vel_trend = "net positive" if recent10["velocity_modifier"].sum() > 0 else "net negative"
        print(f"  OQ: {oq_trend} ({recent10['oq_score'].iloc[0]:.3f} -> {recent10['oq_score'].iloc[-1]:.3f})")
        print(f"  Velocity: {vel_trend} (sum={recent10['velocity_modifier'].sum():+.3f})")
        print(f"  Exit stance: {recent10['exit_stance'].mode().iloc[0] if not recent10['exit_stance'].empty else 'N/A'}")
        print(f"  OQ grade distribution: {dict(recent10['oq_grade'].value_counts())}")

    # ── Flags ──
    print(f"\n  [Flags] ({len(all_flags)} found)")
    if all_flags:
        for i, flag in enumerate(all_flags):
            icon = {"warning": "⚠", "info": "ℹ"}.get(flag["severity"], "?")
            print(f"\n  {icon} [{flag['type']}] ({flag['severity']})")
            print(f"    {flag['message']}")
            print(f"    → {flag['suggestion']}")
    else:
        print(f"  No behavioral anomalies detected.")
        print(f"  System behavior appears stable.")

    # ── System health score ──
    n_warnings = sum(1 for f in all_flags if f["severity"] == "warning")
    n_info = sum(1 for f in all_flags if f["severity"] == "info")
    if n_warnings == 0 and n_info == 0:
        health = "CLEAN — no concerns"
    elif n_warnings == 0:
        health = "OBSERVE — informational flags only"
    elif n_warnings <= 2:
        health = "WATCH — behavioral anomalies present, monitor closely"
    else:
        health = "ALERT — multiple warnings, review policy interactions"

    print(f"\n  {'='*66}")
    print(f"  HEALTH: {health}")
    print(f"  {'='*66}")
    print()

    # Save flag log
    if all_flags:
        flag_path = OUTPUT_DIR / "telemetry" / "behavioral_flags.json"
        flag_path.parent.mkdir(parents=True, exist_ok=True)
        import json
        existing = []
        if flag_path.exists():
            try:
                existing = json.loads(flag_path.read_text())
            except Exception:
                pass
        existing.append({
            "checked_at": datetime.now().isoformat(),
            "n_days": len(df),
            "flags": all_flags,
            "health": health,
        })
        flag_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
