from datetime import date

import numpy as np
import pandas as pd
import pytest

from polgb_curve import floaters
from polgb_curve.bonds import schedule, series_maturity, years
from polgb_curve.calendar import settlement_date
from polgb_curve.engine import Curve

CURVE = Curve(np.array([0.06, -0.02, 0.01, -0.005]), (1.0, 4.0))


def _curves(start='2025-06-02', end='2026-03-31'):
    days = pd.bdate_range(start, end)
    b = CURVE.beta
    return pd.DataFrame([dict(date=d.strftime('%Y-%m-%d'), model='NSS', status='ok', beta0=b[0], beta1=b[1],
                              beta2=b[2], beta3=b[3]) for d in days])


def _fair_clean(series: str, trade: date, dm: float) -> float:
    """The module's own pricing, with an unchanged curve: a WZ coupon reset at the period start."""
    mat = series_maturity(series)
    settle = settlement_date(trade)
    _, pays = schedule(mat, settle, months=6)
    t = np.array([years(settle, x) for x in pays])
    D = CURVE.discount(t)
    c = floaters._simple(CURVE, 0.5 if series.startswith('WZ') else 0.25)
    return 100 * (1 + c * 0.5) * D[0] - 100 * c * (0.5 - t[0]) - 100 * dm * float(np.full(len(t), 0.5) @ D)


@pytest.mark.parametrize('series', ['WZ1129', 'NZ0331'])
def test_recovers_the_margin_it_was_priced_at(series):
    trade = date(2026, 3, 10)
    panel = pd.DataFrame([dict(series=series, isin='X', date=pd.Timestamp(trade),
                               fix_price=_fair_clean(series, trade, 0.0075))])
    dm = floaters.discount_margins(panel, _curves())
    assert dm.loc[pd.Timestamp(trade), series] == pytest.approx(0.0075, abs=1e-9)


def test_short_and_long_bonds_are_left_out():
    trade = date(2026, 3, 10)
    panel = pd.DataFrame([dict(series=s, isin=s, date=pd.Timestamp(trade), fix_price=99.0)
                          for s in ('WZ0526', 'WZ0939', 'PS0731')])
    assert floaters.discount_margins(panel, _curves()).empty


def test_index_ignores_bonds_entering_and_leaving():
    d = pd.bdate_range('2026-01-05', periods=4)
    dm = pd.DataFrame({'A': [0.010, 0.011, 0.012, np.nan], 'B': [np.nan, 0.020, 0.021, 0.022],
                       'C': [0.030, 0.031, np.nan, 0.033]}, index=d)
    idx = floaters.dm_index(dm)
    assert idx.iloc[0] == pytest.approx(0.020)          # first day's mean margin
    assert idx.diff().iloc[1] == pytest.approx(0.001)   # A and C both +1bp; B's entry moves nothing
    assert idx.diff().iloc[2] == pytest.approx(0.001)
    assert idx.diff().iloc[3] == pytest.approx(0.0)     # only B is priced on both days: carried


def test_a_later_window_joins_the_stored_level():
    d = pd.bdate_range('2026-01-05', periods=5)
    window = pd.Series([0.50, 0.51, 0.52, 0.53, 0.54], index=d)
    stored = pd.Series([1.24, 1.25], index=d[:2])
    joined = floaters.continue_index(window, stored, d[2])
    assert joined.tolist() == pytest.approx([1.26, 1.27, 1.28]) and joined.index[0] == d[2]
    assert floaters.continue_index(window, None, d[3]).tolist() == [0.53, 0.54]
    far = pd.Series([1.0], index=pd.DatetimeIndex(['2025-01-06']))
    assert floaters.continue_index(window, far, d[2]).empty  # joining would break the chain
