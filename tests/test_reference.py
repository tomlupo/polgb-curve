from datetime import date

import numpy as np
import pandas as pd
import pytest

from polgb_curve.bonds import price_from_ytm, regular_accrued, schedule
from polgb_curve.calendar import settlement_date
from polgb_curve.reference import BondReference, infer_bond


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


MAT = date(2031, 4, 25)


def _panel(n):
    return _synthetic(5.75, MAT, n=n).assign(series='PS0431', isin='PL0000000001')


class Figi:
    """OpenFIGI's stand-in: ``known`` ISINs -> (coupon, maturity); counts the questions."""
    def __init__(self, known=None):
        self.known, self.asked = known or {}, []

    def __call__(self, isins, cache):
        self.asked.append(list(isins))
        rows = [(i, *self.known[i]) for i in isins if i in self.known]
        return pd.DataFrame(rows, columns=['isin', 'figi_coupon', 'figi_maturity']).set_index('isin')


def test_known_terms_are_looked_up_once(tmp_path):
    figi = Figi({'PL0000000001': (5.75, MAT)})
    for _ in range(2):
        ref = BondReference(tmp_path, figi).terms(_panel(10))
        assert ref.coupon_pct.tolist() == [5.75] and ref.source.tolist() == ['openfigi']
        assert ref.coupon_check.tolist() == ['agrees']
    assert len(figi.asked) == 1


def test_a_new_bond_is_unknown_then_inferred_then_looked_up(tmp_path):
    figi = Figi()
    store = BondReference(tmp_path, figi)
    assert store.terms(_panel(1)).empty and not store.path.exists()  # one price fixes no coupon
    ref = store.terms(_panel(10))
    assert ref.source.tolist() == ['inferred'] and ref.coupon_pct.tolist() == [5.75]
    figi.known['PL0000000001'] = (5.75, MAT)
    ref = store.terms(_panel(10))
    assert ref.source.tolist() == ['openfigi'] and len(figi.asked) == 3


def test_a_stored_row_without_terms_is_repaired(tmp_path):
    """v0.3.0 could store a new bond with no coupon or maturity, and every later fit failed on it."""
    figi = Figi({'PL0000000001': (5.75, MAT)})
    pd.DataFrame([dict(isin='PL0000000001', series='PS0431', source='inferred', coupon_check='n/a',
                       coupon_pct=np.nan, maturity=None)]).to_csv(tmp_path / 'reference.csv', index=False)
    assert BondReference(tmp_path, figi).terms(_panel(1)).coupon_pct.tolist() == [5.75]


def test_openfigi_does_not_remember_an_unknown_bond(tmp_path, monkeypatch):
    import json

    from polgb_curve import reference
    answers = [[{'warning': 'No identifier found.'}], [{'data': [{'ticker': 'POLGB 5.75 04/25/31'}]}]]

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self):
            return json.dumps(answers.pop(0)).encode()

    monkeypatch.setattr(reference, 'urlopen', lambda *a, **k: Response())
    assert reference.openfigi(['PL0000000001'], tmp_path).empty
    assert reference.openfigi(['PL0000000001'], tmp_path).figi_coupon.tolist() == [5.75]
    assert len(reference.openfigi(['PL0000000001'], tmp_path)) == 1 and not answers
