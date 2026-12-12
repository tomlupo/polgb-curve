from datetime import date

import numpy as np
import pandas as pd
import pytest

from polgb_curve.calendar import settlement_date
from polgb_curve.reference import infer_bond, price_from_ytm, regular_accrued, schedule


def test_schedule_annual_anniversaries():
    prev, dates = schedule(date(2029, 4, 25), date(2026, 12, 15))
    assert prev == date(2026, 4, 25)
    assert dates == [date(2027, 4, 25), date(2028, 4, 25), date(2029, 4, 25)]


def test_zero_coupon_par_at_zero_yield():
    assert price_from_ytm(0, date(2028, 1, 25), date(2026, 12, 15), 0.0) == pytest.approx(100)


def _synthetic(coupon, mat, ytm=0.055, n=40):
    rows = []
    for d in pd.bdate_range('2026-01-05', periods=n, freq='5B'):
        s = settlement_date(d.date())
        clean = price_from_ytm(coupon, mat, s, ytm) - regular_accrued(coupon, mat, s)
        rows.append(dict(date=d, fix_price=round(clean, 2), ytm_pct=ytm * 100))
    return pd.DataFrame(rows)


@pytest.mark.parametrize('coupon,mat', [(5.75, date(2031, 4, 25)), (8.5, date(2030, 11, 12)), (2.5, date(2029, 7, 24))])
def test_infer_bond_recovers_coupon_and_maturity(coupon, mat):
    series = f'PS{mat.month:02d}{mat.year % 100:02d}'
    c, m, score = infer_bond(_synthetic(coupon, mat), series)
    assert c == coupon and m == mat and np.isfinite(score)
