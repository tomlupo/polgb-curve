"""Bond reference data: coupon and maturity per ISIN.

Primary source is OpenFIGI (ticker 'POLGB <coupon> <mm/dd/yy>'), which also covers matured
bonds. As an independent check, the coupon and maturity day are inferred from BondSpot's own
price/yield pairs: the regular accrual that best matches the accrued interest implied by
the fixing yield.
"""
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .bonds import NOMINAL, price_from_ytm, regular_accrued, schedule, series_maturity
from .calendar import settlement_date

FIGI_URL = 'https://api.openfigi.com/v3/mapping'
log = logging.getLogger(__name__)
TICKER = re.compile(r'POLGB\s+([\d.]+)\s+(\d{2}/\d{2}/\d{2})')


# --- OpenFIGI ---------------------------------------------------------------------------

def openfigi(isins, cache: Path, pause: float = 2.6) -> pd.DataFrame:
    """Coupon and maturity from OpenFIGI, cached in <cache>/openfigi.json (keyless API limits)."""
    path = Path(cache) / 'openfigi.json'
    store = json.loads(path.read_text()) if path.exists() else {}
    todo = sorted(i for i in set(isins) if not store.get(i))  # an unknown bond is asked for again
    for k in range(0, len(todo), 10):
        batch = todo[k:k + 10]
        body = json.dumps([{'idType': 'ID_ISIN', 'idValue': i} for i in batch]).encode()
        req = Request(FIGI_URL, data=body, headers={'Content-Type': 'application/json'})
        if k:
            time.sleep(pause)
        try:
            with urlopen(req, timeout=30) as r:
                answers = json.loads(r.read())
        except OSError as e:
            log.warning('OpenFIGI not reached (%s); %d bonds left for the next run', e, len(todo) - k)
            break
        store.update({i: res['data'] for i, res in zip(batch, answers, strict=True) if res.get('data')})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(store, indent=1))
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
    obs = obs.sort_values('date')
    if len(obs) > max_obs:
        obs = obs.iloc[np.linspace(0, len(obs) - 1, max_obs).astype(int)]
    rows = [(settlement_date(d.date()), p, y / 100) for d, p, y in zip(obs.date, obs.fix_price, obs.ytm_pct, strict=True)]
    best = None
    for day in DAYS:
        mat = series_maturity(series, day)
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


COLUMNS = ['isin', 'series', 'first_seen', 'last_seen', 'inferred_coupon', 'inferred_maturity', 'inference_score',
           'figi_coupon', 'figi_maturity', 'coupon_pct', 'maturity', 'source', 'coupon_check']
#: Worst accrual mismatch (per 100) at which terms inferred from prices are used on their own.
MAX_SCORE = 0.05


def _quoted(panel: pd.DataFrame) -> pd.DataFrame:
    return panel[panel.series.str.fullmatch(NOMINAL) & panel.fix_price.notna() & panel.ytm_pct.notna()]


def build_reference(panel: pd.DataFrame, lookup=None) -> pd.DataFrame:
    """One row per nominal ISIN quoted in the panel: coupon_pct, maturity, source, checks.

    ``lookup``: ISINs -> frame of figi_coupon / figi_maturity (see :func:`openfigi`); None uses
    inference alone. ``source`` is 'openfigi', 'inferred' or 'unknown' (no terms yet).
    """
    rows = []
    for isin, g in _quoted(panel).groupby('isin'):
        c, m, score = infer_bond(g, g.series.iloc[0]) or (np.nan, None, np.nan)
        rows.append(dict(isin=isin, series=g.series.iloc[0], first_seen=g.date.min().date(), last_seen=g.date.max().date(),
                         inferred_coupon=c, inferred_maturity=m, inference_score=score))
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    ref = pd.DataFrame(rows).set_index('isin')
    figi = lookup(ref.index.tolist()) if lookup else pd.DataFrame(columns=['figi_coupon', 'figi_maturity'])
    ref = ref.join(figi)
    has, usable = ref.figi_coupon.notna(), ref.inference_score <= MAX_SCORE
    ref['coupon_pct'] = ref.figi_coupon.where(has, ref.inferred_coupon.where(usable)).astype(float)
    ref['maturity'] = ref.figi_maturity.where(has, ref.inferred_maturity.where(usable))
    ref['source'] = np.select([has, usable], ['openfigi', 'inferred'], 'unknown')
    ref['coupon_check'] = np.select([~has, ref.inferred_coupon.isna(), ref.inferred_coupon == ref.figi_coupon],
                                    ['n/a', 'pending', 'agrees'], 'DIFFERS')
    return ref.reset_index().sort_values('maturity', key=pd.to_datetime)[COLUMNS]


class BondReference:
    """Coupon and maturity of every nominal bond, kept in ``<data>/reference.csv``.

    ``terms(panel)`` answers for the bonds in a panel and looks up what it lacks. A bond OpenFIGI
    does not know yet gets terms inferred from its prices (three sessions are enough) and is asked
    for again on the next call; a bond with no terms at all is left out of the answer and never
    stored, so the curve skips it and flags it ``no_reference``.
    """

    def __init__(self, data: Path | str, lookup=openfigi, use_openfigi: bool = True):
        self.data = Path(data)
        self.path = self.data / 'reference.csv'
        self._lookup = (lambda isins: lookup(isins, self.data)) if use_openfigi else None

    def stored(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=COLUMNS)
        ref = pd.read_csv(self.path)
        return ref[ref.coupon_pct.notna() & ref.maturity.notna()]

    def terms(self, panel: pd.DataFrame, rebuild: bool = False) -> pd.DataFrame:
        """Terms of the panel's nominal bonds and every bond stored before. ``rebuild`` redoes the panel's."""
        ref = self.stored()
        final = ref[ref.coupon_check != 'pending']
        if self._lookup:
            final = final[final.source == 'openfigi']
        quoted = _quoted(panel)
        todo = set(quoted['isin']) - (set() if rebuild else set(final['isin']))
        if not todo:
            return ref
        new = build_reference(quoted[quoted['isin'].isin(todo)], self._lookup)
        unknown = new[new.source == 'unknown']
        if len(unknown):
            log.warning('no coupon or maturity yet, left out: %s', ', '.join(unknown.series))
        new = new[new.source != 'unknown']
        parts = [f for f in (ref[~ref['isin'].isin(new['isin'])], new) if len(f)]
        if not len(new):
            return ref
        ref = pd.concat(parts, ignore_index=True).sort_values('maturity', key=pd.to_datetime)
        self.data.mkdir(parents=True, exist_ok=True)
        ref.to_csv(self.path, index=False)
        return ref
