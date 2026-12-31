import pandas as pd
import pytest

from polgb_curve.yieldcartography import compare, daily

PAYLOAD = {'ts_daily': {'dates': ['2026-12-09', '2026-12-10', '2026-12-11', '2026-12-14'],
                        'y1': [4.0, 4.1, 4.0, None], 'y2': [4.4, 4.5, 4.45, 4.5],
                        'y5': [5.4, 5.5, 5.45, 5.5], 'y10': [6.2, 6.3, 6.25, 6.3]}}


def test_daily_parses_tenors_and_gaps():
    df = daily(PAYLOAD)
    assert list(df.columns) == [1, 2, 5, 10]
    assert df.loc['2026-12-14', 1] != df.loc['2026-12-14', 1]  # NaN kept


@pytest.mark.parametrize('tenor', [5, 10])
def test_compare_identical_moves(tenor):
    yc = daily(PAYLOAD)
    flat = yc[tenor].to_numpy() - 0.1  # a flat curve 10 bp under YieldCartography at this tenor
    curves = pd.DataFrame({'date': yc.index.strftime('%Y-%m-%d'), 'model': 'NSS', 'status': 'ok',
                           'beta0': flat / 100, 'beta1': 0.0, 'beta2': 0.0, 'beta3': 0.0})
    _, s = compare(curves, yc)
    s = s.set_index('tenor')
    assert s.loc[tenor, 'mean_gap_bp'] == pytest.approx(-10)
    assert s.loc[tenor, 'change_corr'] == pytest.approx(1)
    assert s.loc[tenor, 'mean_abs_change_diff_bp'] == pytest.approx(0, abs=1e-9)
    assert set(s.index) == {1, 2, 5, 10}
