"""BondSpot Treasury bond fixing pages: fetch, cache and parse.

One page per trading day at https://www.bondspot.pl/fixing_obligacji; history goes back to
26 Nov 2004. Pages are cached gzipped as <cache>/fixings/YYYYMMDD.html.gz. A weekend or
holiday returns a page without a fixing table: parse_fixing() returns None for it.
"""
import gzip
import re
import time
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from lxml import html

URL = 'https://www.bondspot.pl/fixing_obligacji?date={d:%Y%m%d}&month={d:%m}&year={d:%Y}'
HEADERS = {'User-Agent': 'Mozilla/5.0 (polgb-curve; +https://github.com/tomlupo/polgb-curve)'}
COLUMNS = {'Nazwa': 'series', 'ISIN': 'isin', 'Cena K': 'bid_price', 'Cena S': 'ask_price',
           'Rent.K': 'bid_ytm_pct', 'Rent.S': 'ask_ytm_pct', 'Cena fix': 'fix_price', 'Rent fix': 'ytm_pct'}
FIRST_DAY = date(2004, 11, 26)


def fetch_fixing(d: date, timeout: int = 40, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            with urlopen(Request(URL.format(d=d), headers=HEADERS), timeout=timeout) as r:
                return r.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError('unreachable')


def cache_path(cache: Path, d: date) -> Path:
    return Path(cache) / 'fixings' / f'{d:%Y%m%d}.html.gz'


def sync(cache: Path, start: date = FIRST_DAY, end: date | None = None, pause: float = 1.0,
         refetch_days: int = 0, log=print) -> int:
    """Download every weekday in [start, end] not yet cached. Returns pages fetched.

    refetch_days re-downloads the most recent N calendar days (a page fetched before the
    fixing was published is cached without a table).
    """
    end = end or date.today()
    fetched, d = 0, start
    while d <= end:
        p = cache_path(cache, d)
        stale = refetch_days and (end - d).days < refetch_days
        if d.weekday() < 5 and (stale or not p.exists()):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(gzip.compress(fetch_fixing(d)))
            fetched += 1
            if fetched % 100 == 0:
                log(f'fetched {fetched} pages, at {d}')
            time.sleep(pause)
        d += timedelta(days=1)
    return fetched


def parse_fixing(source: str, expected_date: str) -> pd.DataFrame | None:
    tree = html.fromstring(source)
    heading = re.search(r'FIXING\s+(?:(PIERWSZY|DRUGI)\s+)?SPW,\s*Data:\s*(\d{4}-\d{2}-\d{2})', tree.text_content())
    if not heading:
        return None
    if heading[2] != expected_date:
        raise ValueError(f'Wrong observation date: {heading[2]} != {expected_date}')
    tables = [t for t in pd.read_html(StringIO(source), thousands=None) if {'ISIN', 'Cena fix', 'Rent fix'}.issubset(t.columns)]
    if len(tables) != 1:
        raise ValueError('Expected exactly one fixing table')
    df = tables[0].rename(columns=COLUMNS)[list(COLUMNS.values())]
    for c in list(COLUMNS.values())[2:]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', '.'), errors='coerce')
    crossed = df.bid_price > df.ask_price
    df.loc[crossed, ['bid_price', 'ask_price']] = np.nan
    df['date'] = pd.Timestamp(expected_date)
    df['session'] = {None: 'single', 'PIERWSZY': 'first', 'DRUGI': 'second'}[heading[1]]
    if df['isin'].duplicated().any() or not df['isin'].str.fullmatch(r'PL\d{10}').all():
        raise ValueError('Duplicate or malformed ISIN')
    return df


def load_panel(cache: Path, start: date | None = None, end: date | None = None) -> pd.DataFrame:
    """All cached fixings as one frame (all instruments, one row per date x ISIN)."""
    frames = []
    for p in sorted((Path(cache) / 'fixings').glob('*.html.gz')):
        d = date(int(p.name[:4]), int(p.name[4:6]), int(p.name[6:8]))
        if (start and d < start) or (end and d > end):
            continue
        f = parse_fixing(gzip.decompress(p.read_bytes()).decode('utf-8', 'replace'), d.isoformat())
        if f is not None:
            frames.append(f)
    if not frames:
        return pd.DataFrame(columns=[*COLUMNS.values(), 'date', 'session'])
    return pd.concat(frames, ignore_index=True)
