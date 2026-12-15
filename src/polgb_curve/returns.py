"""Constant-maturity return factors from the fitted curves.

A key-rate factor is the one-period return of a synthetic bond held from one fixing to the
next: bought at par (``kind='par'``, annual coupon = that day's par yield) or as a zero-coupon
bond (``kind='zero'``) of ``n`` years, repriced on the next fixing's curve after ageing by the
elapsed time. Unlike a yield change, the return carries the bond's carry and roll-down, so a
fund's return regressed on these factors gives key-rate durations and attribution that add
up to money. Each return is split, on the zero-coupon bond, into:

- ``carry``: the yield earned with the curve unchanged and maturity fixed, z(n)·dt;
- ``rolldown``: repricing on the unchanged curve at the shorter maturity n - dt;
- ``rate``: the effect of the curve moving at n - dt, -(n - dt)·dz.

On a log-return the three are exact (the zero's yield enters linearly), so nothing is left
over; a convexity term appears only in simple returns.
"""
import numpy as np
import pandas as pd

from .engine import MODELS, Curve

TENORS = (1, 2, 3, 5, 7, 10)


def curves_by_date(curves: pd.DataFrame, model: str = 'NSS') -> pd.Series:
    """``date -> Curve`` from curves.csv rows with status ok."""
    ok = curves[(curves.model == model) & (curves.status == 'ok')].copy()
    ok['date'] = pd.to_datetime(ok['date'])
    cols = [c for c in ('beta0', 'beta1', 'beta2', 'beta3') if c in ok and ok[c].notna().any()]
    taus = MODELS[model]
    return pd.Series([Curve(np.asarray(b, float), taus) for b in ok[cols[:2 + len(taus)]].to_numpy()],
                     index=ok['date']).sort_index()


def _par_price(c: Curve, coupon: float, n: float) -> float:
    """Dirty price per 1 of an annual-coupon bond with ``n`` years left (coupons at n, n-1, ...)."""
    times = np.arange(n, 0, -1.0)[::-1]
    times = times[times > 1e-9]
    cf = np.full(len(times), coupon)
    cf[-1] += 1.0
    return float(cf @ c.discount(times))


def factor_returns(curves: pd.DataFrame, tenors=TENORS, kind: str = 'par', model: str = 'NSS') -> pd.DataFrame:
    """``date x tenor`` returns (decimal) from the previous ok fixing to ``date``.

    ``kind='par'``: buy an n-year par bond at the previous fixing, reprice it on the new
    curve ``dt`` later (coupon accrual included in the dirty price). ``kind='zero'``: the
    n-year zero-coupon bond. Dates with a gap of more than 7 calendar days are left NaN.
    """
    cs = curves_by_date(curves, model)
    out = {}
    for (d0, c0), (d1, c1) in zip(cs.items(), list(cs.items())[1:]):
        dt = (d1 - d0).days / 365
        if dt <= 0 or dt > 7 / 365:
            continue
        row = {}
        for n in tenors:
            if kind == 'zero':
                row[n] = float(c1.discount([n - dt])[0] / c0.discount([n])[0] - 1)
            else:
                cpn = c0.par(n)
                row[n] = _par_price(c1, cpn, n - dt) / _par_price(c0, cpn, n) - 1
        out[d1] = row
    df = pd.DataFrame.from_dict(out, orient='index').sort_index()
    df.index.name = 'date'
    return df


def zero_decomposition(curves: pd.DataFrame, n: float, model: str = 'NSS', horizon: str | None = None) -> pd.DataFrame:
    """Log-return of the n-year zero split into carry, rolldown, rate, convexity, residual.

    ``horizon``: None for fixing-to-fixing, or a pandas offset alias ('QE', 'ME') to hold
    the bond from one period end to the next (the bond is re-bought at n years each period).
    Components are in bp of log-return and sum exactly to ``total``.
    """
    cs = curves_by_date(curves, model)
    if horizon:
        cs = cs.groupby(cs.index.to_period(horizon.rstrip('E') if horizon.endswith('E') else horizon)).last()
        cs.index = cs.index.to_timestamp(how='end').normalize()
    rows = []
    for (d0, c0), (d1, c1) in zip(cs.items(), list(cs.items())[1:]):
        dt = (d1 - d0).days / 365
        m = n - dt
        z0n, z0m, z1m = c0.zero([n])[0], c0.zero([m])[0], c1.zero([m])[0]
        total = n * z0n - m * z1m
        carry = z0n * dt
        roll = m * (z0n - z0m)
        rate = -m * (z1m - z0m)
        rows.append(dict(date=d1, tenor=n, total=total, carry=carry, rolldown=roll, rate=rate))
    df = pd.DataFrame(rows).set_index('date')
    df[df.columns.drop('tenor')] *= 1e4
    return df


def realised_vols(curves: pd.DataFrame, tenors=(0.25, 0.5, 1, 2, 3, 5, 7, 10), horizons=(1, 3, 6, 12),
                  model: str = 'NSS') -> pd.DataFrame:
    """Realised normal volatility (bp per year) of month-end constant-maturity zero yields.

    For each horizon h (months), the standard deviation of h-month changes, annualised by
    sqrt(12/h), over the whole sample. Overlapping changes: descriptive, not independent.
    """
    cs = curves_by_date(curves, model)
    me = cs.groupby(cs.index.to_period('M')).last()
    z = pd.DataFrame({t: [c.zero([t])[0] * 1e4 for c in me] for t in tenors}, index=me.index.to_timestamp('M'))
    rows = []
    for h in horizons:
        d = z.diff(h).dropna()
        rows.append(pd.Series(d.std() * np.sqrt(12 / h), name=h))
    out = pd.DataFrame(rows)
    out.index.name = 'horizon_m'
    return out


def monthly_zeros(curves: pd.DataFrame, maturities_m=range(3, 121, 3), model: str = 'NSS') -> pd.DataFrame:
    """Month-end zero yields (decimal, continuously compounded) at maturities in months."""
    cs = curves_by_date(curves, model)
    me = cs.groupby(cs.index.to_period('M')).last()
    return pd.DataFrame({m: [c.zero([m / 12])[0] for c in me] for m in maturities_m},
                        index=me.index.to_timestamp('M'))
