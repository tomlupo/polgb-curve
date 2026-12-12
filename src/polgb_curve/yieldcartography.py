"""YieldCartography's daily Polish zero curve, for comparison only.

YieldCartography (https://yieldcartography.com) publishes NSS zero-coupon estimates of the Polish
government curve for **personal and academic use**. This module reads the public JSON its own
curves page loads (no login, no key) and caches it under ``<data>/yieldcartography.json``. It is
an independent cross-check of the BondSpot curve, not an input to it. Do not redistribute what
you fetch.
"""
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from .bondspot import HEADERS

URL = 'https://yieldcartography.com/data/yields.json?v=7'
TENORS = {'y1': 1, 'y2': 2, 'y5': 5, 'y10': 10}


def fetch(data: Path, timeout: float = 60) -> Path:
    """Download the JSON and cache it; returns the cache path."""
    with urlopen(Request(URL, headers=HEADERS), timeout=timeout) as r:
        payload = json.loads(r.read().decode('utf-8'))
    if 'ts_daily' not in payload:
        raise ValueError('YieldCartography JSON has no ts_daily block; the layout changed')
    path = Path(data) / 'yieldcartography.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding='utf-8')
    return path


def daily(payload: dict) -> pd.DataFrame:
    """``date x tenor`` zero yields in percent (columns 1, 2, 5, 10)."""
    ts = payload['ts_daily']
    df = pd.DataFrame({TENORS[k]: ts[k] for k in TENORS}, index=pd.to_datetime(ts['dates']))
    df.index.name = 'date'
    return df.apply(pd.to_numeric, errors='coerce').sort_index()


def load(data: Path) -> pd.DataFrame:
    return daily(json.loads((Path(data) / 'yieldcartography.json').read_text(encoding='utf-8')))


def compare(curves: pd.DataFrame, yc: pd.DataFrame, model: str = 'NSS') -> tuple[pd.DataFrame, pd.DataFrame]:
    """Our zero rates against YieldCartography's, per tenor.

    Returns ``(daily, summary)``. ``daily`` has, per date and tenor, both levels, the gap and
    both daily changes in bp. ``summary`` has per tenor the paired days, mean and mean absolute
    gap, the correlation of daily changes, their mean absolute difference and the largest one.
    Levels differ by construction (different bond sets, weights and compounding), so the
    change statistics are the meaningful check.
    """
    ours = curves[(curves.model == model) & (curves.status == 'ok')].copy()
    ours['date'] = pd.to_datetime(ours['date'])
    ours = ours.set_index('date').sort_index()
    rows, summary = [], []
    for t in yc.columns:
        col = f'zero_{t}y'
        if col not in ours:
            continue
        pair = pd.concat({'ours': ours[col], 'yc': yc[t]}, axis=1).dropna()
        if pair.empty:
            continue
        d = pair.diff() * 100
        out = pair.assign(tenor=t, gap_bp=(pair.ours - pair.yc) * 100,
                          ours_change_bp=d.ours, yc_change_bp=d.yc)
        rows.append(out.reset_index())
        ch = d.dropna()
        diff = (ch.ours - ch.yc).abs()
        summary.append(dict(
            tenor=t, days=len(pair), first=pair.index[0].date(), last=pair.index[-1].date(),
            mean_gap_bp=out.gap_bp.mean(), mean_abs_gap_bp=out.gap_bp.abs().mean(),
            change_corr=ch.ours.corr(ch.yc) if len(ch) > 2 else float('nan'),
            mean_abs_change_diff_bp=diff.mean(), max_change_diff_bp=diff.max(),
            max_change_diff_date=diff.idxmax().date() if len(diff) else None))
    daily_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return daily_df, pd.DataFrame(summary)
