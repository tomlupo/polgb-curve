"""Bond reference data: coupon and maturity per ISIN.

Primary source is OpenFIGI (ticker 'POLGB <coupon> <mm/dd/yy>'), which also covers matured
bonds. As an independent check, the coupon and maturity day are inferred from BondSpot's own
price/yield pairs: the regular accrual that best matches the accrued interest implied by
the fixing yield.
"""
import json
import re
import time
from datetime import date, datetime
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .calendar import settlement_date

NOMINAL = r'(OK|PS|DS|WS)\d{4}'  # zero-coupon and fixed-coupon; floaters/linkers excluded
FIGI_URL = 'https://api.openfigi.com/v3/mapping'
TICKER = re.compile(r'POLGB\s+([\d.]+)\s+(\d{2}/\d{2}/\d{2})')


# --- cash-flow conventions -------------------------------------------------------------

def schedule(maturity: date, settle: date):
    """Unadjusted annual coupon dates after settle, and the previous coupon date."""
    dates, y = [], settle.year - 1
    while True:
        try:
            d = maturity.replace(year=y)
        except ValueError:
            d = maturity.replace(year=y, day=28)
        if d > settle:
            dates.append(d)
        if d >= maturity:
            break
        y += 1
    try:
        prev = dates[0].replace(year=dates[0].year - 1)
    except ValueError:
        prev = dates[0].replace(year=dates[0].year - 1, day=28)
    return prev, dates


def price_from_ytm(coupon: float, maturity: date, settle: date, ytm: float) -> float:
    """Dirty price per 100 from a BondSpot fixing yield.

    Annual compounding, ACT/365 exponents; simple yield in the final coupon period.
    """
    _, dates = schedule(maturity, settle)
    if len(dates) == 1:
        basis = 366 if maturity.year % 4 == 0 else 365
        return (100 + coupon) / (1 + ytm * (dates[0] - settle).days / basis)
    t = np.array([(d - settle).days for d in dates]) / 365
    cf = np.full(len(dates), float(coupon))
    cf[-1] += 100
    return float(cf @ (1 + ytm) ** -t)


def regular_accrued(coupon: float, maturity: date, settle: date) -> float:
    prev, dates = schedule(maturity, settle)
    return coupon * (settle - prev).days / (dates[0] - prev).days


# --- OpenFIGI ---------------------------------------------------------------------------

def openfigi(isins, cache: Path, pause: float = 2.6) -> pd.DataFrame:
    """Coupon and maturity from OpenFIGI, cached in <cache>/openfigi.json (keyless API limits)."""
    path = Path(cache) / 'openfigi.json'
    store = json.loads(path.read_text()) if path.exists() else {}
    todo = sorted(set(isins) - set(store))
    for k in range(0, len(todo), 10):
        batch = todo[k:k + 10]
        body = json.dumps([{'idType': 'ID_ISIN', 'idValue': i} for i in batch]).encode()
        req = Request(FIGI_URL, data=body, headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=30) as r:
            for i, res in zip(batch, json.loads(r.read()), strict=True):
                store[i] = res.get('data', [])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(store, indent=1))
        time.sleep(pause)
    rows = []
    for isin in isins:
        for item in store.get(isin, []):
            m = TICKER.search(item.get('ticker', ''))
            if m:
                rows.append(dict(isin=isin, figi_coupon=float(m[1]),
                                 figi_maturity=datetime.strptime(m[2], '%m/%d/%y').date()))
                break
    return pd.DataFrame(rows, columns=['isin', 'figi_coupon', 'figi_maturity']).set_index('isin')


# --- inference from BondSpot ------------------------------------------------------------

DAYS = (25,) + tuple(d for d in range(1, 29) if d != 25)
COUPONS = np.round(np.arange(0.125, 10.01, 0.125), 3)


def infer_bond(obs: pd.DataFrame, series: str, max_obs: int = 60):
    """(coupon, maturity, median abs accrual mismatch) for one ISIN's fixing rows."""
    mm, yy = int(series[2:4]), 2000 + int(series[4:6])
    obs = obs.sort_values('date')
    if len(obs) > max_obs:
        obs = obs.iloc[np.linspace(0, len(obs) - 1, max_obs).astype(int)]
    rows = [(settlement_date(d.date()), p, y / 100) for d, p, y in zip(obs.date, obs.fix_price, obs.ytm_pct, strict=True)]
    best = None
    for day in DAYS:
        mat = date(yy, mm, day)
        usable = [r for r in rows if r[0] < mat]
        for c in ([0.0] if series.startswith('OK') else COUPONS):
            errs = []
            for s, clean, y in usable:
                _, dates = schedule(mat, s)
                if (dates[0] - s).days < 21:  # ex-coupon window
                    continue
                errs.append(price_from_ytm(c, mat, s, y) - clean - regular_accrued(c, mat, s))
            if len(errs) < 3:
                continue
            score = float(np.median(np.abs(errs)))
            if best is None or score < best[2] * (1 if day == 25 else 0.8):
                best = (float(c), mat, score)
    return best


def build_reference(panel: pd.DataFrame, cache: Path, use_openfigi: bool = True) -> pd.DataFrame:
    """One row per nominal ISIN in the panel: coupon_pct, maturity, source, checks."""
    nominal = panel[panel.series.str.fullmatch(NOMINAL) & panel.fix_price.notna() & panel.ytm_pct.notna()]
    rows = []
    for isin, g in nominal.groupby('isin'):
        inferred = infer_bond(g, g.series.iloc[0])
        rows.append(dict(isin=isin, series=g.series.iloc[0], first_seen=g.date.min().date(), last_seen=g.date.max().date(),
                         inferred_coupon=inferred[0] if inferred else np.nan,
                         inferred_maturity=inferred[1] if inferred else None,
                         inference_score=inferred[2] if inferred else np.nan))
    ref = pd.DataFrame(rows).set_index('isin')
    figi = openfigi(ref.index.tolist(), cache) if use_openfigi else pd.DataFrame(columns=['figi_coupon', 'figi_maturity'])
    ref = ref.join(figi)
    has = ref.figi_coupon.notna()
    ref['coupon_pct'] = ref.figi_coupon.where(has, ref.inferred_coupon)
    ref['maturity'] = ref.figi_maturity.where(has, ref.inferred_maturity)
    ref['source'] = np.where(has, 'openfigi', 'inferred')
    ref['coupon_check'] = np.where(has, np.where(ref.inferred_coupon == ref.figi_coupon, 'agrees', 'DIFFERS'), 'n/a')
    return ref.reset_index().sort_values('maturity')
