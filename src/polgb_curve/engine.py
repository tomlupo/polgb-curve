"""Price-fitted Nelson-Siegel(-Svensson) discount curve for nominal Polish government bonds.

Each day, every coupon and principal of the eligible bonds is discounted with one curve,
and the curve coefficients are chosen to match dirty prices (clean fixing + accrued),
weighted by the bid-ask width (the liquidity weighting the fixing pages allow). Decay
constants are fixed, so day-to-day changes come from prices, not from the optimiser
switching between shapes. Optionally the short end is anchored: the instantaneous short
rate (beta0 + beta1) is pulled toward the NBP reference rate as one soft pseudo-observation,
so the sub-1y segment, where few bonds trade, follows policy rather than extrapolation.
Rates are decimal, continuously compounded, ACT/365F from settlement.
"""
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .calendar import following, settlement_date
from .reference import NOMINAL, price_from_ytm, regular_accrued, schedule

MODELS = {'NSS': (1.0, 4.0), 'NS': (2.0,)}
TENORS = (1, 2, 3, 5, 7, 10)
SHORT = {'3m': 0.25, '6m': 0.5}
#: An anchor miss of this many bp weighs like a one-half-spread price miss.
ANCHOR_BP = 25.0


@dataclass
class Bond:
    series: str
    isin: str
    maturity: date
    settlement: date
    payment_dates: list
    times: np.ndarray
    amounts: np.ndarray
    clean: float
    accrued: float
    bid: float
    ask: float
    quoted_ytm: float
    flag: str = 'ok'

    @property
    def dirty(self):
        return self.clean + self.accrued

    @property
    def dv01(self):
        def pv(y):
            if len(self.times) == 1 and self.times[0] <= 1:
                basis = 366 if self.maturity.year % 4 == 0 else 365
                return self.amounts[0] / (1 + y * (self.payment_dates[0] - self.settlement).days / basis)
            return float(np.sum(self.amounts * (1 + y) ** (-self.times)))
        return (pv(self.quoted_ytm - 1e-4) - pv(self.quoted_ytm + 1e-4)) / 2

    @property
    def price_scale(self):
        # Half quote spread with a 2 bp yield floor: downweight uncertain quotes.
        return max((self.ask - self.bid) / 2, 2 * self.dv01, 0.005)


def build_bonds(trade: date, rows: pd.DataFrame, reference: pd.DataFrame, tolerance: float = 0.05):
    """Eligible bonds for one fixing date. reference is indexed by ISIN.

    Accrued interest follows the regular annual schedule. When BondSpot's own yield implies
    a different accrual by more than `tolerance` (per 100), the bond is either treated as
    ex-coupon (next coupon dropped, negative accrued) if that reconciles it, or skipped.
    """
    s = settlement_date(trade)
    bonds, flags = [], []
    rows = rows[rows.series.str.fullmatch(NOMINAL) & rows.fix_price.notna() & rows.ytm_pct.notna()]
    for r in rows.itertuples():
        if r.isin not in reference.index:
            flags.append(dict(date=trade, series=r.series, flag='no_reference'))
            continue
        c, mat = float(reference.at[r.isin, 'coupon_pct']), reference.at[r.isin, 'maturity']
        if (mat - s).days < 30:
            continue
        _, dates = schedule(mat, s)
        y = r.ytm_pct / 100
        implied = price_from_ytm(c, mat, s, y) - r.fix_price
        acc = regular_accrued(c, mat, s) if c else 0.0
        flag = 'ok'
        if abs(implied - acc) > tolerance:
            ex = implied - c * (1 + y) ** -((dates[0] - s).days / 365)
            if c and abs(ex - (acc - c)) <= tolerance:
                flag, acc, dates = 'ex_coupon', acc - c, dates[1:]
            else:
                flags.append(dict(date=trade, series=r.series, flag='convention_mismatch', gap=implied - acc))
                continue
        pay = [following(d) for d in dates]
        amounts = np.full(len(pay), c)
        amounts[-1] += 100
        bid = r.bid_price if np.isfinite(r.bid_price) else r.fix_price
        ask = r.ask_price if np.isfinite(r.ask_price) else r.fix_price
        bonds.append(Bond(r.series, r.isin, mat, s, pay, np.array([(d - s).days / 365 for d in pay]), amounts,
                          r.fix_price, acc, min(bid, r.fix_price), max(ask, r.fix_price), y, flag))
        if flag != 'ok':
            flags.append(dict(date=trade, series=r.series, flag=flag))
    return sorted(bonds, key=lambda b: b.maturity), flags


def zero_basis(t, taus):
    t = np.atleast_1d(np.asarray(t, dtype=float))
    cols = [np.ones_like(t)]
    for k, tau in enumerate(taus):
        x = t / tau
        a = np.ones_like(x)
        np.divide(-np.expm1(-x), x, out=a, where=x != 0)
        if k == 0:
            cols.append(a)
        cols.append(a - np.exp(-x))
    return np.column_stack(cols)


@dataclass
class Curve:
    beta: np.ndarray
    taus: tuple

    def zero(self, t):
        return zero_basis(t, self.taus) @ self.beta

    def discount(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return np.exp(-t * self.zero(t))

    def forward(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        x = t / self.taus[0]
        f = self.beta[0] + self.beta[1] * np.exp(-x) + self.beta[2] * x * np.exp(-x)
        if len(self.taus) == 2:
            x = t / self.taus[1]
            f = f + self.beta[3] * x * np.exp(-x)
        return f

    def par(self, years: int) -> float:
        """Annual-pay par yield for an integer tenor."""
        dfs = self.discount(np.arange(1, int(years) + 1))
        return float((1 - dfs[-1]) / dfs.sum())

    def dirty(self, bond: Bond) -> float:
        return float(bond.amounts @ self.discount(bond.times))


def fit_curve(bonds, taus=MODELS['NSS'], robust=True, anchor: float | None = None) -> Curve:
    """Fit betas to dirty prices. ``anchor``: the short rate (decimal) to pull beta0 + beta1 toward."""
    if len(taus) not in (1, 2) or min(taus) <= 0:
        raise ValueError('Need one or two positive decay constants')
    n = 2 + len(taus)
    times = np.concatenate([b.times for b in bonds])
    amounts = np.concatenate([b.amounts for b in bonds])
    idx = np.repeat(np.arange(len(bonds)), [len(b.times) for b in bonds])
    basis = zero_basis(times, taus)
    target = np.array([b.dirty for b in bonds])
    scale = np.array([b.price_scale for b in bonds])

    def errors(beta):
        pv = amounts * np.exp(-times * (basis @ beta))
        e = (np.bincount(idx, weights=pv, minlength=len(bonds)) - target) / scale
        if anchor is not None and np.isfinite(anchor):
            e = np.append(e, (beta[0] + beta[1] - anchor) / (ANCHOR_BP / 1e4))
        return e

    starts = [np.array([.06, -.03, 0, 0][:n]), np.full(n, .01)]
    fits = [least_squares(errors, x, bounds=(-.3, .3), loss='soft_l1' if robust else 'linear',
                          max_nfev=2000, ftol=1e-11, xtol=1e-11, gtol=1e-10) for x in starts]
    valid = [f for f in fits if f.success and np.isfinite(f.fun).all()]
    if not valid:
        raise ValueError('optimizer did not converge')
    best = min(valid, key=lambda f: f.cost)
    if np.any(np.abs(best.x) > .299):
        raise ValueError('coefficients at bounds')
    curve = Curve(best.x, tuple(taus))
    fwd = curve.forward(np.linspace(0, 10, 401))
    if fwd.min() < -.02 or fwd.max() > .30:
        raise ValueError('implausible forward rates')
    return curve


def residuals(bonds, curve: Curve) -> pd.DataFrame:
    return pd.DataFrame([dict(series=b.series, isin=b.isin, ttm=b.times[-1], clean=b.clean, accrued=b.accrued,
                              model_clean=curve.dirty(b) - b.accrued, flag=b.flag,
                              residual_bp=-(curve.dirty(b) - b.dirty) / b.dv01,
                              inside_quote=b.bid <= curve.dirty(b) - b.accrued <= b.ask) for b in bonds])


def fit_day(trade: date, rows: pd.DataFrame, reference: pd.DataFrame, models=MODELS, min_bonds: int = 8,
            anchor: float | None = None):
    """Fit all models for one date. ``anchor``: short rate in decimal (NBP reference), or None.

    Returns (curve rows, per-bond residuals, flags).
    """
    bonds, flags = build_bonds(trade, rows, reference)
    if len(bonds) < min_bonds:
        return [dict(date=trade, model=m, n_bonds=len(bonds), status='too_few_bonds') for m in models], None, flags
    out, resid = [], None
    for name, taus in models.items():
        base = dict(date=trade, model=name, n_bonds=len(bonds), max_maturity=bonds[-1].times[-1])
        try:
            c = fit_curve(bonds, taus, anchor=anchor)
        except ValueError as e:
            out.append({**base, 'status': f'fit_failed: {e}'})
            continue
        t = residuals(bonds, c)
        r = {**base, 'status': 'ok', 'rmse_bp': float(np.sqrt(np.mean(t.residual_bp ** 2))),
             'long_rmse_bp': float(np.sqrt(np.mean(t.residual_bp[t.ttm > 5] ** 2))) if (t.ttm > 5).any() else np.nan}
        r['anchor_pct'] = anchor * 100 if anchor is not None else np.nan
        for k, t_ in SHORT.items():
            r[f'zero_{k}'] = float(c.zero([t_])[0] * 100)
        for n in TENORS:
            r[f'zero_{n}y'] = float(c.zero([n])[0] * 100)
            r[f'par_{n}y'] = c.par(n) * 100
        r.update({f'beta{i}': float(b) for i, b in enumerate(c.beta)})
        out.append(r)
        if name == 'NSS':
            resid = t.assign(date=trade)
    return out, resid, flags


def build_curves(panel: pd.DataFrame, reference: pd.DataFrame, models=MODELS, log=None,
                 anchor: pd.Series | None = None):
    """Fit every date in panel. Returns (curves, residuals, flags) frames.

    ``anchor``: NBP reference-rate decisions (effective date -> percent, ``nbp.load``); the
    rate in force on each trade date anchors that day's short end. None fits without it.
    """
    ref = reference.set_index('isin') if 'isin' in reference.columns else reference
    ref = ref.assign(maturity=pd.to_datetime(ref.maturity).dt.date)
    curves, resid, flags = [], [], []
    for d, g in panel.groupby('date'):
        a = None
        if anchor is not None:
            past = anchor[anchor.index <= d]
            a = float(past.iloc[-1]) / 100 if len(past) else None
        rows, r, f = fit_day(d.date(), g, ref, models, anchor=a)
        curves += rows
        flags += f
        if r is not None:
            resid.append(r)
        if log and d.month == 1 and d.day <= 3:
            log(f'fitted through {d.date()}')
    return (pd.DataFrame(curves), pd.concat(resid, ignore_index=True) if resid else pd.DataFrame(),
            pd.DataFrame(flags, columns=['date', 'series', 'flag', 'gap']))
