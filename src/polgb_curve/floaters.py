"""Discount margins of Polish floating-rate Treasury bonds, priced off the fitted curve.

WZ bonds pay WIBOR 6M set at the start of each half-year period; NZ bonds pay WIRON
compounded over the period (in arrears). Their rate duration is a few months, but their price
moves with the discount margin (DM) the market asks over the index: a fund holding them carries
spread duration without rate duration.

For a bond with remaining coupon dates t_1 < ... < t_m (semiannual, on the maturity day-month
and six months from it), settlement s, the curve's discount factors D(t) and the coupon of the
running period c (a rate, annual):
  model clean(DM) = 100 * (1 + c * tau_1) * D(t_1) - 100 * c * tau_elapsed - 100 * DM * A
  A = sum_k tau_k * D(t_k)
which is exact for a floater paying the curve's own forwards flat, to first order in DM. So
  DM = (100 * (1 + c * tau_1) * D(t_1) - 100 * c * tau_elapsed - clean) / (100 * A).
The running coupon c: WZ, the curve's simple 6M rate on the period's start (the coupon was set
then; the WIBOR-over-Treasury basis is left in the DM, a slow level, not a weekly move); NZ, the
curve's simple 3M rate on the day (in arrears, nothing is locked). Using the reset-day rate for
WZ is what takes the locked coupon's price effect out of the margin: the margin from price and
time to maturity alone, (100 - P) / T, moves with the rate level between resets.

Maturity: the 25th of the series' month and year (the WZ convention), unless a reference with
``isin``/``maturity`` columns gives it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bonds import FLOATER, schedule, series_maturity, years
from .calendar import settlement_date
from .history import CurveHistory


def _simple(c, t: float) -> float:
    return float((1 / c.discount(t)[0] - 1) / t)


def discount_margins(panel: pd.DataFrame, curves: CurveHistory | pd.DataFrame, model: str = 'NSS',
                     reference: pd.DataFrame | None = None, min_years: float = 1.0,
                     max_years: float = 11.0) -> pd.DataFrame:
    """``date x series`` discount margins (decimal) of the WZ / NZ floaters in a fixing panel.

    ``panel``: :func:`polgb_curve.bondspot.load_panel` rows; ``curves``: the engine's curves table
    covering those dates (and, for WZ, the period starts before them). Bonds with
    ``min_years`` or less, or more than ``max_years``, to maturity are left out.
    """
    history = CurveHistory.of(curves, model)
    if not len(history):
        return pd.DataFrame()
    mats = {}
    if reference is not None and {'isin', 'maturity'} <= set(reference.columns):
        mats = dict(zip(reference['isin'], pd.to_datetime(reference['maturity']).dt.date))
    p = panel[panel['series'].str.fullmatch(FLOATER) & panel['fix_price'].notna()]
    out = {}
    for row in p.itertuples(index=False):
        d = pd.Timestamp(row.date)
        cv = history.on(d)
        if cv is None:
            continue
        mat = mats.get(row.isin) or series_maturity(row.series)
        settle = settlement_date(d.date())
        if not (min_years < years(settle, mat) <= max_years):
            continue
        start, pays = schedule(mat, settle, months=6)
        t = np.array([years(settle, x) for x in pays])
        tau = np.full(len(t), 0.5)
        elapsed = 0.5 - t[0]
        if row.series.startswith('WZ'):
            reset = history.asof(start)
            if reset is None:
                continue
            c = _simple(reset, 0.5)
        else:
            c = _simple(cv, 0.25)
        D = cv.discount(t)
        A = float(tau @ D)
        model_clean = 100 * (1 + c * tau[0]) * D[0] - 100 * c * elapsed
        out[(d, row.series)] = (model_clean - float(row.fix_price)) / (100 * A)
    if not out:
        return pd.DataFrame()
    s = pd.Series(out)
    s.index = s.index.set_names(['date', 'series'])
    return s.unstack('series').sort_index()


def dm_index(dm: pd.DataFrame, min_bonds: int = 2) -> pd.Series:
    """A chained level of the floater margin (decimal): each day the previous level plus the mean
    change of the bonds priced on both days, so a bond entering or leaving moves nothing. Starts at
    the first day's mean margin; a day with fewer than ``min_bonds`` common bonds carries the level."""
    if dm.empty:
        return pd.Series(dtype=float, name='floater_dm', index=pd.DatetimeIndex([]))
    chg = dm.diff()
    n = chg.notna().sum(axis=1)
    step = chg.mean(axis=1, skipna=True).where(n >= min_bonds, 0.0).fillna(0.0)
    step.iloc[0] = dm.iloc[0].mean()
    return step.cumsum().rename('floater_dm')


def continue_index(index: pd.Series, stored: pd.Series | None, start) -> pd.Series:
    """``index`` from ``start`` on, on the scale of the levels ``stored`` before.

    A chained index has an arbitrary origin, so a window computed later is shifted to equal the
    stored level on the newest day before ``start`` that both have. With nothing stored it keeps
    its own origin. Empty when there is no common day: joining would break the chain.
    """
    index, start = index.dropna(), pd.Timestamp(start)
    if stored is None or not len(stored := stored.dropna()):
        return index[index.index >= start]
    common = index.index[index.index < start].intersection(stored.index)
    if common.empty:
        return index.iloc[:0]
    day = common.max()
    return (index + (stored.loc[day] - index.loc[day]))[index.index >= start]
