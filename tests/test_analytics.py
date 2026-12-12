from datetime import date

import numpy as np
import pandas as pd
import pytest

from polgb_curve import nbp, returns, tbsp
from polgb_curve.engine import Curve
from polgb_curve.termpremium import ACM, fit

CURVE = Curve(np.array([0.06, -0.02, 0.01, -0.005]), (1.0, 4.0))


def _curves(days=30, shift_bp=0.0):
    dates = pd.bdate_range('2026-01-05', periods=days)
    rows = []
    for k, d in enumerate(dates):
        b = CURVE.beta + np.array([shift_bp * k / 1e4, 0, 0, 0])
        rows.append(dict(date=d.strftime('%Y-%m-%d'), model='NSS', status='ok', beta0=b[0], beta1=b[1], beta2=b[2], beta3=b[3]))
    return pd.DataFrame(rows)


def test_unchanged_curve_returns_carry_plus_rolldown():
    d = returns.zero_decomposition(_curves(), 5)
    assert np.allclose(d['rate'], 0, atol=1e-9)
    assert np.allclose(d['total'], d['carry'] + d['rolldown'])


def test_parallel_shift_hits_long_tenors_harder():
    f = returns.factor_returns(_curves(shift_bp=1.0))
    assert (f[10] < f[2]).all()
    d = returns.zero_decomposition(_curves(shift_bp=1.0), 10)
    assert d['rate'].iloc[-1] == pytest.approx(-(10 - 1 / 365) * 1, rel=0.01)  # 1 bp on a ~10y zero


def test_krds_sum_to_parallel_duration():
    flows = [(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([5, 5, 5, 5, 105.0])),
             (np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5]), np.r_[np.full(9, 4.0), 104.0])]
    w = np.array([1.0, 2.0])
    k = tbsp.key_rate_durations(flows, w, CURVE, bump_bp=0.01)
    base = sum(wi * a @ CURVE.discount(t) for (t, a), wi in zip(flows, w))
    up = sum(wi * a @ np.exp(-t * (CURVE.zero(t) + 1e-6)) for (t, a), wi in zip(flows, w))
    assert k.sum() == pytest.approx(-(up - base) / (base * 1e-6), rel=1e-3)


def test_nbp_parse_both_layouts():
    archive = b'<a><pozycje obowiazuje_od="2026-03-05"><pozycja id="ref" oprocentowanie="3,75"/></pozycje></a>'
    current = b'<a><tabela><pozycja id="ref" oprocentowanie="4,00" obowiazuje_od="2025-12-04"/></tabela></a>'
    s = pd.concat([nbp.parse(archive), nbp.parse(current)]).sort_index()
    assert nbp.rate_on(s, '2026-01-10') == 4.0 and nbp.rate_on(s, '2026-12-01') == 3.75


def test_acm_reproduces_affine_yields():
    rng = np.random.default_rng(0)
    K, T = 3, 240
    phi = np.diag([0.97, 0.9, 0.8])
    S = np.diag([3e-4, 4e-4, 5e-4]) ** 2
    true = ACM(np.zeros(K), phi, S, np.zeros(K), np.diag([0.02, 0.03, 0.01]), 0.004, np.array([1, 0.5, 0.2]),
               0.0, None, None, None)
    X = np.zeros((T, K))
    for t in range(1, T):
        X[t] = phi @ X[t - 1] + rng.multivariate_normal(np.zeros(K), S)
    mats = np.arange(1, 121)
    Y = pd.DataFrame(true.yields(X, mats), columns=mats)
    _, out = fit(Y, K=3)
    assert (out['fitted'] - out['observed']).abs().max().max() < 0.01  # under 1 bp
    tp = (true.yields(X, mats) - true.yields(X, mats, kind='expected'))[:, -1] * 100
    assert np.corrcoef(tp, out['term_premium'][120])[0, 1] > 0.8


def test_replicate_with_constant_prices_earns_only_accrual():
    ref = pd.DataFrame(dict(isin=['A', 'B'], coupon_pct=[5.0, 0.0], maturity=['2030-10-25', '2028-01-25']))
    dates = pd.bdate_range('2026-03-02', periods=10)
    panel = pd.DataFrame([dict(date=d, isin=i, fix_price=p) for d in dates for i, p in (('A', 100.0), ('B', 90.0))])
    ports = pd.DataFrame(dict(index='TBSP.Index', effective=pd.Timestamp('2026-03-01'), isin=['A', 'B'], n_bonds=[1, 1]))
    rep = tbsp.replicate(panel, ref, ports)
    assert (rep.ret.dropna() > 0).all() and rep.ret.dropna().max() < 5 / 365 / 190 * 4
    assert rep.level.iloc[-1] > 1000


def test_realised_vols_shape():
    v = returns.realised_vols(_curves(days=300, shift_bp=0.5))
    assert list(v.index) == [1, 3, 6, 12] and (v.to_numpy() >= 0).all()


def test_portfolio_cashflows_skips_matured():
    ref = pd.DataFrame(dict(isin=['A', 'B'], coupon_pct=[5.0, 3.0], maturity=['2030-10-25', '2020-01-25']))
    flows, w = tbsp.portfolio_cashflows(pd.Series({'A': 10, 'B': 5}), ref, date(2026, 3, 2))
    assert len(flows) == 1 and w.tolist() == [10.0]
