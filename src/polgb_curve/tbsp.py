"""TBSP.Index family: published portfolios, a replica from fixing prices, and its key-rate durations.

Portfolios (number of bonds per series, rebalanced monthly):

- Dec 2006 to Dec 2019: BondSpot's history page (one form post per month).
- 2020 on: GPW Benchmark's "TBSP.Index po okresowej zmianie portfela" PDFs, found through
  its announcements list. They also carry the GPWB-B1Y3Y/B1Y4Y/B1Y5Y/B3Y5Y/B5Y portfolios.

``replicate`` turns a portfolio history and the fixing panel into a daily total-return
index: holdings fixed between rebalances, valued at dirty fixing prices (clean + regular
accrued), coupons counted on their payment day. ``key_rate_durations`` gives any portfolio's
exposure to triangular bumps of the zero curve at key tenors, so a fund's estimated KRDs can be
read against its benchmark's.
"""
import io
import re
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .bonds import cashflows, regular_accrued, schedule
from .bondspot import HEADERS
from .calendar import following, settlement_date
from .engine import Curve
from .history import CurveHistory

BONDSPOT = 'https://www.bondspot.pl/tbsp_index_portfel'
GPWB = 'https://gpwbenchmark.pl/'
LIST = GPWB + 'komunikaty-i-uchwaly-gpw?ph_main1_offset={}'
MONTHS = {'stycz': 1, 'luty': 2, 'lut': 2, 'marz': 3, 'kwie': 4, 'maj': 5, 'czerw': 6, 'lip': 7, 'sierp': 8,
          'wrze': 9, 'pa': 10, 'listop': 11, 'grud': 12}
INDEX_RE = re.compile(r'^(TBSP\.Index|GPWB-B\w+)\s+po okresowej zmianie portfela w dniu (\d{1,2}) (\w+) (\d{4})', re.M)
ROW_RE = re.compile(r'^\d+\s+(PL\d{10})\s+([A-Z]{2}\d{4})\s+([\d ]+?)\s+(\d+,\d+)\s*$', re.M)


def _get(url, data=None, timeout=60, retries=5):
    body = urlencode(data).encode() if data else None
    for attempt in range(retries):
        try:
            with urlopen(Request(url, data=body, headers=HEADERS), timeout=timeout) as r:
                return r.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(10 * (attempt + 1))


def _month(label: str) -> int:
    low = label.lower()
    for k, v in MONTHS.items():
        if low.startswith(k):
            return v
    raise ValueError(f'unknown Polish month: {label}')


def parse_bondspot_month(html: str) -> pd.DataFrame:
    rows = re.findall(r'<td[^>]*>\s*\d+\s*</td>\s*<td[^>]*>\s*([A-Z]{2}\d{4})\s*</td>\s*<td[^>]*>\s*(PL\d{10})\s*</td>'
                      r'\s*<td[^>]*>\s*([\d\s&nbsp;]+?)\s*</td>\s*<td[^>]*>\s*([\d,]+)%', html)
    return pd.DataFrame([dict(series=s, isin=i, n_bonds=int(re.sub(r'\D', '', n)), share_pct=float(w.replace(',', '.')))
                         for s, i, n, w in rows])


def fetch_bondspot_portfolios(data: Path, pause: float = 1.0, log=print) -> pd.DataFrame:
    """Every month on BondSpot's page; cached per month under <data>/tbsp/bondspot/."""
    cache = Path(data) / 'tbsp' / 'bondspot'
    cache.mkdir(parents=True, exist_ok=True)
    page = _get(BONDSPOT).decode('cp1250', 'replace')
    form = page[page.find('portfolio_month_select_form'):]
    opts = re.findall(r'<option[^>]*value="(\d+)"[^>]*>\s*([^<\s]+)\s+(\d{4})', form[:form.find('</form>')])
    frames = []
    for pid, mon, year in opts:
        path = cache / f'{year}-{_month(mon):02d}.html'
        if not path.exists():
            path.write_bytes(_get(BONDSPOT, {'portfolioId': pid}))
            time.sleep(pause)
        df = parse_bondspot_month(path.read_bytes().decode('cp1250', 'replace'))
        if df.empty:
            log(f'  no rows for {year}-{mon}')
            continue
        # The month's portfolio applies from the first session of that month.
        frames.append(df.assign(index='TBSP.Index', effective=pd.Timestamp(int(year), _month(mon), 1), source='bondspot'))
    return pd.concat(frames, ignore_index=True)


def parse_gpwb_pdf(content: bytes) -> pd.DataFrame:
    from pypdf import PdfReader  # optional dependency: pip install polgb-curve[tbsp]
    text = '\n'.join(p.extract_text() or '' for p in PdfReader(io.BytesIO(content)).pages)
    heads = list(INDEX_RE.finditer(text))
    frames = []
    for k, h in enumerate(heads):
        block = text[h.end():heads[k + 1].start() if k + 1 < len(heads) else len(text)]
        eff = pd.Timestamp(int(h.group(4)), _month(h.group(3)), int(h.group(2)))
        rows = [dict(isin=i, series=s, n_bonds=int(n.replace(' ', '')), share_pct=float(w.replace(',', '.')))
                for i, s, n, w in ROW_RE.findall(block)]
        # The change happens after the session of the named day: holdings apply from the next day.
        frames.append(pd.DataFrame(rows).assign(index=h.group(1), effective=eff + pd.Timedelta(days=1), source='gpwb'))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_gpwb_portfolios(data: Path, until=date(2019, 12, 1), pause: float = 1.0, max_pages: int = 600,
                          log=print) -> pd.DataFrame:
    """Walk GPW Benchmark's announcement list back to ``until``; download each TBSP portfolio PDF."""
    cache = Path(data) / 'tbsp' / 'gpwb'
    cache.mkdir(parents=True, exist_ok=True)
    seen_ids = set()
    for page in range(max_pages):
        html = _get(LIST.format(page * 10)).decode('utf-8', 'replace')
        items = re.findall(r'(\d{2}) (\w+) (\d{4})r\.\s*</[^>]+>.*?href="(komunikaty-i-uchwaly-gpw_czytaj\?cmn_id=(\d+))"[^>]*>\s*([^<]*)',
                           html, re.S)
        if not items:
            break
        oldest = None
        for d, mon, y, href, cid, title in items:
            oldest = date(int(y), _month(mon), int(d))
            if 'TBSP' not in title or cid in seen_ids:
                continue
            seen_ids.add(cid)
            art = cache / f'{cid}.html'
            if not art.exists():
                art.write_bytes(_get(GPWB + href))
                time.sleep(pause)
            for pdf in re.findall(r'href="([^"]+\.pdf)"', art.read_text('utf-8', 'replace'), re.I):
                if not re.search(r'portfel', pdf, re.I):
                    continue
                name = cache / Path(pdf).name
                if not name.exists():
                    name.write_bytes(_get(pdf if pdf.startswith('http') else GPWB + pdf.lstrip('/')))
                    time.sleep(pause)
        time.sleep(pause)
        if oldest and oldest < until:
            break
    frames = []
    for pdf in sorted(cache.glob('*.pdf')):
        try:
            frames.append(parse_gpwb_pdf(pdf.read_bytes()))
        except Exception as e:  # a notice that is not a portfolio table
            log(f'  skipped {pdf.name}: {e}')
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def portfolios(data: Path, refresh: bool = False, log=print) -> pd.DataFrame:
    """All portfolios: ``effective, index, isin, series, n_bonds, share_pct, source``; cached CSV."""
    path = Path(data) / 'tbsp' / 'portfolios.csv'
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=['effective'])
    df = pd.concat([fetch_bondspot_portfolios(data, log=log), fetch_gpwb_portfolios(data, log=log)], ignore_index=True)
    df = df.drop_duplicates(['index', 'effective', 'isin']).sort_values(['index', 'effective', 'series'])
    df.to_csv(path, index=False)
    return df


def _dirty(clean: float, coupon: float, mat: date, trade: date) -> float:
    s = settlement_date(trade)
    return clean + regular_accrued(coupon, mat, s)


def replicate(panel: pd.DataFrame, reference: pd.DataFrame, ports: pd.DataFrame, index: str = 'TBSP.Index') -> pd.DataFrame:
    """Daily total-return replica of ``index`` (base 1000 on the first date).

    Holdings are the latest portfolio effective on or before each date. A day's return is
    sum n·(dirty[t] + coupon paid in (t-1, t]) / sum n·dirty[t-1] - 1 over bonds priced on
    both days. Returns ``date, level, ret, n_bonds, coverage`` (coverage: the share of the
    portfolio's prior-day value that was priced on both days).
    """
    ref = reference.set_index('isin') if 'isin' in reference.columns else reference
    ref = ref.assign(maturity=pd.to_datetime(ref.maturity).dt.date)
    p = ports[ports['index'] == index]
    eff = sorted(p.effective.unique())
    px = panel.pivot_table(index='date', columns='isin', values='fix_price').sort_index()
    out, level, prev = [], 1000.0, None
    for d in px.index:
        holding = [e for e in eff if e <= d]
        if not holding:
            continue
        h = p[p.effective == holding[-1]].set_index('isin').n_bonds
        h = h[h.index.isin(ref.index)]
        dirty = {}
        for isin in h.index:
            c = px.at[d, isin] if isin in px.columns else np.nan
            if np.isfinite(c):
                dirty[isin] = _dirty(c, float(ref.at[isin, 'coupon_pct']), ref.at[isin, 'maturity'], d.date())
        if prev is not None:
            pd_, pdirty, ph = prev
            common = [i for i in ph.index if i in pdirty and i in dirty]
            num = den = 0.0
            for i in common:
                cpn, mat = float(ref.at[i, 'coupon_pct']), ref.at[i, 'maturity']
                s0, s1 = settlement_date(pd_.date()), settlement_date(d.date())
                paid = cpn if cpn and any(s0 < following(x) <= s1 for x in schedule(mat, s0)[1][:2]) else 0.0
                if mat <= s1:
                    paid += 100.0  # redemption
                num += ph[i] * (dirty[i] + paid)
                den += ph[i] * pdirty[i]
            total = sum(ph[i] * pdirty[i] for i in ph.index if i in pdirty)
            if den > 0:
                r = num / den - 1
                level *= 1 + r
                out.append(dict(date=d, level=level, ret=r, n_bonds=len(common), coverage=den / total if total else np.nan))
        else:
            out.append(dict(date=d, level=level, ret=np.nan, n_bonds=len(dirty), coverage=np.nan))
        prev = (d, dirty, h)
    return pd.DataFrame(out)


def key_rate_durations(flows: list[tuple[np.ndarray, np.ndarray]], weights: np.ndarray, curve: Curve,
                       keys=(1, 2, 3, 5, 7, 10), bump_bp: float = 1.0) -> pd.Series:
    """Key-rate durations (years) of a portfolio of cash-flow streams on ``curve``.

    Each key tenor's zero rate is bumped by a triangular shape peaking at that tenor and
    reaching zero at the neighbouring keys (flat beyond the ends), so the KRDs sum to the
    portfolio's effective duration to a parallel zero shift. ``flows``: per holding,
    (times in years, amounts); ``weights``: holding sizes.
    """
    keys = np.asarray(keys, float)

    def pv(shift_fn):
        tot = 0.0
        for (t, a), w in zip(flows, weights):
            tot += w * float(a @ np.exp(-t * (curve.zero(t) + shift_fn(t))))
        return tot

    base = pv(lambda t: 0.0)
    h = bump_bp / 1e4
    out = {}
    for k, key in enumerate(keys):
        def tri(t, k=k):
            return h * np.interp(t, keys, np.eye(len(keys))[k], left=1.0 if k == 0 else 0.0,
                                 right=1.0 if k == len(keys) - 1 else 0.0)
        out[f'krd_{int(key)}y'] = -(pv(tri) - base) / (base * h)
    return pd.Series(out)


def portfolio_cashflows(holdings: pd.Series, reference: pd.DataFrame, trade: date):
    """(times, amounts) per held ISIN at ``trade``'s settlement, and the weights (n_bonds)."""
    ref = reference.set_index('isin') if 'isin' in reference.columns else reference
    s = settlement_date(trade)
    flows, w = [], []
    for isin, n in holdings.items():
        if isin not in ref.index:
            continue
        c, mat = float(ref.at[isin, 'coupon_pct']), pd.Timestamp(ref.at[isin, 'maturity']).date()
        if mat <= s:
            continue
        flows.append(cashflows(c, mat, s)[1:])
        w.append(n)
    return flows, np.asarray(w, float)


def monthly_key_rate_durations(ports: pd.DataFrame, reference: pd.DataFrame, curves: CurveHistory | pd.DataFrame,
                               index: str = 'TBSP.Index') -> pd.DataFrame:
    """Key-rate durations of ``index``'s portfolio in force on each month's last fitted date."""
    p = ports[ports['index'] == index]
    rows = []
    for d, curve in CurveHistory.of(curves).month_ends().items():
        eff = p.effective[p.effective <= d]
        if eff.empty:
            continue
        flows, w = portfolio_cashflows(p[p.effective == eff.max()].set_index('isin').n_bonds, reference, d.date())
        if flows:
            rows.append({'index': index, 'date': d, **key_rate_durations(flows, w, curve).to_dict()})
    return pd.DataFrame(rows)
