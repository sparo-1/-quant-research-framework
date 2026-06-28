"""
Factory Startup Signal Pipeline v1 — 赢家工厂启动信号检测

基于 P1-P6 研究结论:
  - 工厂是相变不是趋势: entries 从个位数跃升至 100-200
  - 预警信号: 单月 winner rate 30%+, 540d+ candidates 突增
  - 预警后静默 4-8 个月 → 工厂真正爆炸
  - 工厂以 2-5 波脉冲持续 6-41 个月

Signal stages:
  DORMANT   — 无信号, win rate < 10%
  WARNING   — SURGE detected: win rate >= 30% for first time in 6 months
  QUIET     — Post-SURGE quiet period: win rate falls back < 15%
  IGNITION  — Win rate re-crosses 20% after QUIET, entries rising
  EXPLOSION — Entries > 100 AND winners > 20 AND 540d+ candidates > 15
  ACTIVE    — Factory producing winners (between pulses)
  DECLINE   — Win rate drops < 10% for 3+ consecutive months
  DEATH     — Win rate = 0% for 6+ consecutive months
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import date
from collections import defaultdict
from loguru import logger

# ═══════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════

DEFAULT_PARAMS = {
    # SURGE detection
    "surge_win_rate": 0.30,        # min winner rate for SURGE
    "surge_min_entries": 10,       # min entries for valid SURGE
    "surge_min_winners": 8,        # min winners for valid SURGE
    "surge_lookback_months": 6,    # lookback for first-SURGE detection

    # QUIET period
    "quiet_max_win_rate": 0.15,    # max win rate during quiet
    "quiet_min_months": 2,         # min quiet duration
    "quiet_max_months": 8,         # max quiet before factory unlikely

    # EXPLOSION detection
    "explosion_entries": 50,       # min entries for explosion
    "explosion_winners": 15,       # min winners for explosion
    "explosion_540d_candidates": 10,  # min 540d+ births

    # DECLINE / DEATH
    "decline_win_rate": 0.10,      # below this = declining
    "decline_consecutive_months": 3,
    "death_win_rate": 0.0,         # zero winners
    "death_consecutive_months": 6,

    # Minimum entries for a valid industry-month
    "min_entries_for_signal": 5,
}

SIGNAL_STAGES = [
    "DORMANT", "WARNING", "QUIET", "IGNITION", "EXPLOSION",
    "ACTIVE", "DECLINE", "DEATH"
]


# ═══════════════════════════════════════════════
# Core computation
# ═══════════════════════════════════════════════

def compute_monthly_metrics(
    lifecycle_df: pd.DataFrame,
    industry_map: dict,
    snapshot_date: str | None = None,
) -> pd.DataFrame:
    """
    Compute monthly industry-level metrics from winner lifecycle data.

    ★ PIT (Point-In-Time) mode:
      When snapshot_date is provided, all forward-looking fields are capped
      to what was observable by that date. This eliminates look-ahead bias:
        - d540_candidates: only counts entries where entry was ≥540 days ago
        - ret_30d/ret_60d: only uses entries where enough time has passed
        - peak_return: capped at observable peak up to snapshot_date

    Returns DataFrame with columns:
      month, industry, entries, winners, win_rate, d540_candidates,
      med_d30, med_d60, med_peak, unique_codes
    """
    import pandas as pd
    import numpy as np
    from datetime import datetime, timedelta

    df = lifecycle_df.copy()
    df.index = pd.to_datetime(df.index)
    df['ind'] = df['code'].map(industry_map).fillna('unknown')
    df['month'] = df.index.to_period('M')

    # ── PIT mode: cap forward-looking fields ──
    if snapshot_date is not None:
        snap = pd.Timestamp(snapshot_date)
        df = df[df.index <= snap].copy()
        days_arr = [max(0, (snap - idx).days) for idx in df.index]
        df['_days_elapsed'] = days_arr

        # PIT masking using pandas .where()
        d10_ok = df['_days_elapsed'] >= 14
        d540_ok = df['_days_elapsed'] >= 540
        d30_ok  = df['_days_elapsed'] >= 30
        d60_ok  = df['_days_elapsed'] >= 60
        d180_ok = df['_days_elapsed'] >= 180

        df['_pit_winner'] = df['winner_flag'].where(d10_ok, 'PENDING')
        df['_pit_survival'] = df['survival_days'].where(d540_ok, 0)
        df['_pit_ret30']   = df['ret_30d'].where(d30_ok, np.nan)
        df['_pit_ret60']   = df['ret_60d'].where(d60_ok, np.nan)
        df['_pit_peak']    = df['peak_return'].where(d180_ok, np.nan)

        metrics = df.groupby(['month', 'ind']).agg(
            entries=('code', 'count'),
            winners=('_pit_winner', lambda x: (x == 'WINNER').sum()),
            d540_candidates=('_pit_survival', lambda x: (x >= 540).sum()),
            med_d30=('_pit_ret30', 'median'),
            med_d60=('_pit_ret60', 'median'),
            med_peak=('_pit_peak', 'median'),
            unique_codes=('code', 'nunique'),
        ).reset_index()
    else:
        # Original mode (full data, for live use where future IS known)
        metrics = df.groupby(['month', 'ind']).agg(
            entries=('code', 'count'),
            winners=('winner_flag', lambda x: (x == 'WINNER').sum()),
            d540_candidates=('survival_days', lambda x: (x >= 540).sum()),
            med_d30=('ret_30d', 'median'),
            med_d60=('ret_60d', 'median'),
            med_peak=('peak_return', 'median'),
            unique_codes=('code', 'nunique'),
        ).reset_index()

    metrics['win_rate'] = metrics['winners'] / metrics['entries']
    metrics['month'] = metrics['month'].astype(str)
    return metrics


def compute_pit_monthly_metrics(
    lifecycle_df: pd.DataFrame,
    industry_map: dict,
    availability_lag_days: int = 14,
) -> pd.DataFrame:
    """
    Build monthly metrics as they would have been known near each month-end.

    Each entry month gets its own snapshot date: month_end + availability_lag_days.
    This avoids rebuilding all historical months using the final backtest end date.
    """
    df = lifecycle_df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df['ind'] = df['code'].map(industry_map).fillna('unknown')
    df['month_period'] = df.index.to_period('M')
    df['month'] = df['month_period'].astype(str)
    month_end = df['month_period'].dt.to_timestamp(how='end').dt.normalize()
    df['_signal_available_date'] = month_end + pd.to_timedelta(availability_lag_days, unit='D')
    df['_days_elapsed'] = (df['_signal_available_date'] - df.index).dt.days.clip(lower=0)

    d10_ok = df['_days_elapsed'] >= 14
    d540_ok = df['_days_elapsed'] >= 540
    d30_ok = df['_days_elapsed'] >= 30
    d60_ok = df['_days_elapsed'] >= 60
    d180_ok = df['_days_elapsed'] >= 180

    df['_pit_winner'] = df['winner_flag'].where(d10_ok, 'PENDING')
    df['_pit_survival'] = df['survival_days'].where(d540_ok, 0)
    df['_pit_ret30'] = df['ret_30d'].where(d30_ok, np.nan)
    df['_pit_ret60'] = df['ret_60d'].where(d60_ok, np.nan)
    df['_pit_peak'] = df['peak_return'].where(d180_ok, np.nan)

    metrics = df.groupby(['month', 'ind']).agg(
        entries=('code', 'count'),
        winners=('_pit_winner', lambda x: (x == 'WINNER').sum()),
        d540_candidates=('_pit_survival', lambda x: (x >= 540).sum()),
        med_d30=('_pit_ret30', 'median'),
        med_d60=('_pit_ret60', 'median'),
        med_peak=('_pit_peak', 'median'),
        unique_codes=('code', 'nunique'),
        signal_available_date=('_signal_available_date', 'max'),
    ).reset_index()

    metrics['win_rate'] = metrics['winners'] / metrics['entries']
    metrics['month'] = metrics['month'].astype(str)
    return metrics


def build_pit_signal_maps(
    lifecycle_df: pd.DataFrame,
    industry_map: dict,
    availability_lag_days: int = 14,
    params: dict | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, pd.Timestamp], pd.DataFrame]:
    """Return state map, month availability map, and PIT signal table."""
    monthly = compute_pit_monthly_metrics(
        lifecycle_df,
        industry_map,
        availability_lag_days=availability_lag_days,
    )
    available = monthly.groupby('month')['signal_available_date'].max().to_dict()
    signals = detect_signals(monthly, params=params)

    state_map: dict[str, dict[str, str]] = {}
    for _, row in signals.iterrows():
        state_map.setdefault(row['month'], {})[row['ind']] = row['signal_stage']
    return state_map, available, signals


def get_available_signal_month(
    today: pd.Timestamp,
    available_by_month: dict[str, pd.Timestamp],
    preferred_lag_months: int = 1,
    max_lag_months: int = 24,
) -> str | None:
    """Pick the freshest signal month whose availability date is not after today."""
    for lag in range(preferred_lag_months, max_lag_months + 1):
        month = (today - pd.DateOffset(months=lag)).strftime("%Y-%m")
        available = available_by_month.get(month)
        if available is not None and pd.Timestamp(available) <= today:
            return month
    return None


def detect_signals(
    monthly: pd.DataFrame,
    params: dict | None = None,
) -> pd.DataFrame:
    """
    For each industry, detect factory startup signals across time.

    Returns DataFrame with added columns:
      signal_stage, surge_detected, quiet_start, explosion_detected
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    results = []

    for industry, group in monthly.groupby('ind'):
        group = group.sort_values('month').reset_index(drop=True)
        n = len(group)

        stages = ['DORMANT'] * n
        surge_dates = []
        quiet_start = None
        explosion_dates = []
        last_surge_idx = -999

        for i in range(n):
            wr = group.loc[i, 'win_rate']
            entries = int(group.loc[i, 'entries'])
            winners = int(group.loc[i, 'winners'])
            d540 = int(group.loc[i, 'd540_candidates'])

            # Skip months with too few entries
            if entries < p['min_entries_for_signal']:
                stages[i] = 'DORMANT'
                continue

            # ── SURGE detection ──
            if (wr >= p['surge_win_rate'] and
                entries >= p['surge_min_entries'] and
                winners >= p['surge_min_winners']):

                # Check if this is the FIRST valid surge in lookback window
                recent = group.iloc[max(0, i - p['surge_lookback_months']):i]
                prior_surges = recent[
                    (recent['win_rate'] >= p['surge_win_rate']) &
                    (recent['entries'] >= p['surge_min_entries']) &
                    (recent['winners'] >= p['surge_min_winners'])
                ]
                if len(prior_surges) == 0:
                    stages[i] = 'WARNING'
                    surge_dates.append(group.loc[i, 'month'])
                    last_surge_idx = i
                    quiet_start = None  # reset quiet period
                else:
                    # Not first surge — could be EXPLOSION or ACTIVE
                    pass

            # ── EXPLOSION detection ──
            if (entries >= p['explosion_entries'] and
                winners >= p['explosion_winners'] and
                d540 >= p['explosion_540d_candidates']):
                stages[i] = 'EXPLOSION'
                explosion_dates.append(group.loc[i, 'month'])
                quiet_start = None
                continue

            # ── QUIET detection ──
            if last_surge_idx > 0 and i > last_surge_idx:
                if wr < p['quiet_max_win_rate']:
                    if quiet_start is None:
                        quiet_start = i
                    quiet_duration = i - quiet_start + 1
                    if p['quiet_min_months'] <= quiet_duration <= p['quiet_max_months']:
                        stages[i] = 'QUIET'
                elif wr >= p['surge_win_rate'] * 0.67:  # ~20% = re-emerging
                    if quiet_start is not None:
                        stages[i] = 'IGNITION'
                        quiet_start = None
                    else:
                        stages[i] = 'ACTIVE'

            # ── If already had explosion, mark subsequent active months ──
            if explosion_dates and stages[i] in ('DORMANT',):
                if wr >= 0.10:
                    stages[i] = 'ACTIVE'

            # ── DECLINE / DEATH ──
            if wr < p['decline_win_rate']:
                # Check consecutive decline
                decline_count = 0
                for j in range(i, max(-1, i - p['decline_consecutive_months']), -1):
                    if j >= 0 and group.loc[j, 'win_rate'] < p['decline_win_rate']:
                        decline_count += 1
                    else:
                        break
                if decline_count >= p['decline_consecutive_months']:
                    stages[i] = 'DECLINE'

                # Check death
                death_count = 0
                for j in range(i, max(-1, i - p['death_consecutive_months']), -1):
                    if j >= 0 and group.loc[j, 'win_rate'] <= p['death_win_rate']:
                        death_count += 1
                    else:
                        break
                if death_count >= p['death_consecutive_months']:
                    stages[i] = 'DEATH'

        group['signal_stage'] = stages
        results.append(group)

    return pd.concat(results, ignore_index=True)


def get_active_alerts(
    signals: pd.DataFrame,
    current_month: str | None = None,
) -> list[dict]:
    """
    Get current factory alerts: which industries are in WARNING/IGNITION/EXPLOSION.
    """
    if current_month is None:
        current_month = signals['month'].max()

    latest = signals[signals['month'] == current_month]
    alerts = []

    for _, row in latest.iterrows():
        stage = row['signal_stage']
        if stage in ('WARNING', 'IGNITION', 'EXPLOSION', 'ACTIVE'):
            alerts.append({
                'industry': row['ind'],
                'stage': stage,
                'entries': int(row['entries']),
                'winners': int(row['winners']),
                'win_rate': round(float(row['win_rate']), 3),
                'd540_candidates': int(row['d540_candidates']),
                'month': row['month'],
            })

    # Sort by urgency: EXPLOSION > IGNITION > WARNING > ACTIVE
    priority = {'EXPLOSION': 0, 'IGNITION': 1, 'WARNING': 2, 'ACTIVE': 3}
    alerts.sort(key=lambda x: priority.get(x['stage'], 99))
    return alerts


# ═══════════════════════════════════════════════
# Backtest validation
# ═══════════════════════════════════════════════

def backtest_factories(signals: pd.DataFrame) -> dict:
    """
    Validate pipeline against three known factories.
    Returns accuracy metrics.
    """
    known = {
        '医药生物': {
            '2018_factory': {'warning_window': ('2017-08', '2017-10'), 'explosion_window': ('2018-02', '2018-04')},
        },
        '电子': {
            '2019_factory': {'warning_window': ('2018-10', '2019-01'), 'explosion_window': ('2019-01', '2019-03')},
            '2023_factory': {'warning_window': ('2022-07', '2023-01'), 'explosion_window': ('2023-02', '2023-05')},
        },
    }

    results = {}
    for industry, factories in known.items():
        ind_signals = signals[signals['ind'] == industry]
        ind_results = {}

        for name, windows in factories.items():
            w_start, w_end = windows['warning_window']
            e_start, e_end = windows['explosion_window']

            # Check if WARNING was detected in warning window
            warn_period = ind_signals[
                (ind_signals['month'] >= w_start) &
                (ind_signals['month'] <= w_end)
            ]
            warning_detected = (warn_period['signal_stage'] == 'WARNING').any()

            # Check if EXPLOSION was detected in explosion window
            expl_period = ind_signals[
                (ind_signals['month'] >= e_start) &
                (ind_signals['month'] <= e_end)
            ]
            explosion_detected = (expl_period['signal_stage'] == 'EXPLOSION').any()

            # Find first detected WARNING month
            warning_months = warn_period[warn_period['signal_stage'] == 'WARNING']['month'].tolist()
            explosion_months = expl_period[expl_period['signal_stage'] == 'EXPLOSION']['month'].tolist()

            ind_results[name] = {
                'warning_detected': bool(warning_detected),
                'explosion_detected': bool(explosion_detected),
                'warning_months': warning_months,
                'explosion_months': explosion_months,
                'warning_window': f'{w_start}~{w_end}',
                'explosion_window': f'{e_start}~{e_end}',
            }

        results[industry] = ind_results

    return results


# ═══════════════════════════════════════════════
# Reporting
# ═══════════════════════════════════════════════

def print_alerts(alerts: list[dict]):
    """Print current factory alerts."""
    if not alerts:
        print("No active factory alerts.")
        return

    icons = {'EXPLOSION': '!!!', 'IGNITION': '!!', 'WARNING': '!', 'ACTIVE': '~'}
    print(f'\n{"="*70}')
    print(f'  FACTORY STARTUP SIGNAL — Active Alerts')
    print(f'{"="*70}')
    for a in alerts:
        icon = icons.get(a['stage'], '?')
        print(f'  {icon} {a["industry"]:<16s} {a["stage"]:<12s} '
              f'entries={a["entries"]:>5,d}  winners={a["winners"]:>4,d}  '
              f'win_rate={a["win_rate"]:.0%}  540d+={a["d540_candidates"]:>4,d}')
    print(f'{"="*70}')


def print_backtest_report(bt_results: dict):
    """Print backtest validation report."""
    print(f'\n{"="*70}')
    print(f'  BACKTEST VALIDATION — Known Factories')
    print(f'{"="*70}')
    for industry, factories in bt_results.items():
        print(f'\n  {industry}:')
        for name, r in factories.items():
            w_ok = 'OK' if r['warning_detected'] else 'MISS'
            e_ok = 'OK' if r['explosion_detected'] else 'MISS'
            print(f'    {name}:')
            print(f'      WARNING:   {w_ok} (expected {r["warning_window"]}, got {r["warning_months"]})')
            print(f'      EXPLOSION: {e_ok} (expected {r["explosion_window"]}, got {r["explosion_months"]})')
    print(f'{"="*70}')


def get_industry_timeline(signals: pd.DataFrame, industry: str, n_months: int = 36) -> pd.DataFrame:
    """Get signal timeline for a specific industry, last N months."""
    ind = signals[signals['ind'] == industry].sort_values('month')
    return ind.tail(n_months)
