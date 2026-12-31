from datetime import date

import numpy as np
import pandas as pd
import pytest

from polgb_curve.bonds import price_from_ytm, regular_accrued, schedule
from polgb_curve.calendar import settlement_date
from polgb_curve.engine import Curve, build_bonds, fit_curve, fit_day

TRUE = Curve(np.array([0.06, -0.02, 0.01, -0.005]), (1.0, 4.0))
TRADE = date(2026, 12, 11)
BONDS = [('OK', 0.0, date(2027, 7, 25)), ('PS', 3.75, date(2028, 5, 25)), ('OK', 0.0, date(2029, 1, 25)),
         ('PS', 5.75, date(2029, 10, 25)), ('PS', 4.5, date(2030, 7, 25)), ('PS', 4.75, date(2031, 10, 25)),
         ('DS', 1.75, date(2032, 4, 25)), ('DS', 6.0, date(2033, 10, 25)), ('DS', 5.0, date(2035, 10, 25)),
         ('DS', 5.25, date(2036, 4, 25))]


def _market(trade=TRADE):
    """Fixing rows priced exactly off TRUE, with the BondSpot yield solved from that price."""
    from scipy.optimize import brentq
    s = settlement_date(trade)
    rows, ref = [], []
    for k, (kind, c, mat) in enumerate(BONDS):
        _, dates = schedule(mat, s)
        t = np.array([(d - s).days / 365 for d in dates])
        cf = np.full(len(t), c)
        cf[-1] += 100
        dirty = float(cf @ TRUE.discount(t))
        acc = regular_accrued(c, mat, s) if c else 0.0
        y = brentq(lambda y, c=c, mat=mat, dirty=dirty: price_from_ytm(c, mat, s, y) - dirty, -0.05, 0.3)
        isin = f'PL{k:010d}'
        series = f'{kind}{mat.month:02d}{mat.year % 100:02d}'
        rows.append(dict(series=series, isin=isin, fix_price=dirty - acc, ytm_pct=y * 100,
                         bid_price=dirty - acc - .05, ask_price=dirty - acc + .05))
        ref.append(dict(isin=isin, coupon_pct=c, maturity=mat))
    return pd.DataFrame(rows), pd.DataFrame(ref).set_index('isin')


def test_fit_recovers_true_curve():
    rows, ref = _market()
    bonds, flags = build_bonds(TRADE, rows, ref)
    assert len(bonds) == len(BONDS) and not flags
    fitted = fit_curve(bonds)
    grid = np.array([1, 2, 5, 9])
    assert np.abs(fitted.zero(grid) - TRUE.zero(grid)).max() < 2e-4


def test_fit_day_outputs_par_and_zero():
    rows, ref = _market()
    out, resid, _ = fit_day(TRADE, rows, ref)
    nss = next(r for r in out if r['model'] == 'NSS')
    assert nss['status'] == 'ok' and nss['rmse_bp'] < 1
    assert nss['par_10y'] == pytest.approx(TRUE.par(10) * 100, abs=0.05)
    assert len(resid) == len(BONDS)


def test_mismatched_reference_is_flagged_not_fitted():
    rows, ref = _market()
    ref.loc[ref.index[3], 'coupon_pct'] = 9.0
    bonds, flags = build_bonds(TRADE, rows, ref)
    assert len(bonds) == len(BONDS) - 1
    assert flags[0]['flag'] == 'convention_mismatch'


@pytest.mark.parametrize('column', ['coupon_pct', 'maturity'])
def test_a_bond_without_terms_is_left_out_and_flagged(column):
    rows, ref = _market()
    ref[column] = ref[column].astype(object)
    ref.loc[ref.index[3], column] = None
    bonds, flags = build_bonds(TRADE, rows, ref)
    assert len(bonds) == len(BONDS) - 1 and flags[0]['flag'] == 'no_reference'
