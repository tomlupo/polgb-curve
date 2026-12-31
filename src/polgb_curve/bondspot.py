"""BondSpot Treasury bond fixing pages: fetch, cache and parse.

One page per trading day at https://www.bondspot.pl/fixing_obligacji; history goes back to
26 Nov 2004. :class:`FixingArchive` keeps them gzipped as <data>/fixings/YYYYMMDD.html.gz and
knows what each page is before it stores it:

- a fixing of the day asked for: stored; a first-session fixing is asked for again for a week,
  since the second session replaces it;
- BondSpot's page with no fixing (a holiday, or a day whose fixing is not published yet):
  stored only once the day can no longer get one;
- anything else (a maintenance page, another day's fixing, a cut connection): never stored.
"""
import gzip
import logging
import re
import time
from datetime import date, timedelta
from http.client import HTTPException
from io import StringIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from lxml import html
from lxml.etree import ParserError

from .calendar import is_business_day

URL = 'https://www.bondspot.pl/fixing_obligacji?date={d:%Y%m%d}&month={d:%m}&year={d:%Y}'
HEADERS = {'User-Agent': 'Mozilla/5.0 (polgb-curve; +https://github.com/tomlupo/polgb-curve)'}
COLUMNS = {'Nazwa': 'series', 'ISIN': 'isin', 'Cena K': 'bid_price', 'Cena S': 'ask_price',
           'Rent.K': 'bid_ytm_pct', 'Rent.S': 'ask_ytm_pct', 'Cena fix': 'fix_price', 'Rent fix': 'ytm_pct'}
FIRST_DAY = date(2004, 11, 26)
#: Days after which a page without a fixing is a day without one, not a fixing still to come.
SETTLED_DAYS = 7
log = logging.getLogger(__name__)


class BadPage(ValueError):
    """The page is not BondSpot's fixing page of the day asked for."""


def fetch_fixing(d: date, timeout: int = 40, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            with urlopen(Request(URL.format(d=d), headers=HEADERS), timeout=timeout) as r:
                return r.read()
        except (OSError, HTTPException):
            if attempt == retries - 1:
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError('unreachable')


def parse_fixing(source: str, expected_date: str) -> pd.DataFrame | None:
    """The page's fixing, or None for a BondSpot page without one. Raises BadPage for any other page."""
    try:
        tree = html.fromstring(source)
    except (ParserError, ValueError) as e:
        raise BadPage(f'{expected_date}: unreadable page ({e})') from e
    heading = re.search(r'FIXING\s+(?:(PIERWSZY|DRUGI)\s+)?SPW,\s*Data:\s*(\d{4}-\d{2}-\d{2})', tree.text_content())
    if not heading:
        if 'Fixing obligacji' not in tree.text_content():
            raise BadPage(f'{expected_date}: not a BondSpot fixing page')
        return None
    if heading[2] != expected_date:
        raise BadPage(f'Wrong observation date: {heading[2]} != {expected_date}')
    tables = [t for t in pd.read_html(StringIO(source), thousands=None) if {'ISIN', 'Cena fix', 'Rent fix'}.issubset(t.columns)]
    if len(tables) != 1:
        raise BadPage(f'{expected_date}: expected exactly one fixing table')
    df = tables[0].rename(columns=COLUMNS)[list(COLUMNS.values())]
    for c in list(COLUMNS.values())[2:]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', '.'), errors='coerce')
    crossed = df.bid_price > df.ask_price
    df.loc[crossed, ['bid_price', 'ask_price']] = np.nan
    df['date'] = pd.Timestamp(expected_date)
    df['session'] = {None: 'single', 'PIERWSZY': 'first', 'DRUGI': 'second'}[heading[1]]
    if df['isin'].duplicated().any() or not df['isin'].str.fullmatch(r'PL\d{10}').all():
        raise BadPage(f'{expected_date}: duplicate or malformed ISIN')
    return df


def _weekdays(start: date, end: date):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


class FixingArchive:
    """The fixing pages kept under ``<data>/fixings``.

    ``sync`` brings a span of days up to date and decides itself which pages are missing or still
    provisional; ``panel`` reads the stored fixings as one table. ``fetch`` (day -> page bytes)
    replaces the network in tests.
    """

    def __init__(self, data: Path | str, fetch=fetch_fixing):
        self.root = Path(data) / 'fixings'
        self._fetch = fetch

    def _path(self, d: date) -> Path:
        return self.root / f'{d:%Y%m%d}.html.gz'

    def _read(self, d: date) -> pd.DataFrame | None:
        path = self._path(d)
        try:
            page = gzip.decompress(path.read_bytes())
        except (EOFError, OSError) as e:
            raise BadPage(f'{path} is damaged ({e}); delete it and sync again') from e
        return parse_fixing(page.decode('utf-8', 'replace'), d.isoformat())

    def days(self) -> list[date]:
        """Days with a stored page, ascending."""
        names = sorted(p.name[:8] for p in self.root.glob('*.html.gz'))
        return [date(int(n[:4]), int(n[4:6]), int(n[6:8])) for n in names]

    def _complete(self, d: date, today: date) -> bool:
        if not self._path(d).exists():
            return False
        if (today - d).days >= SETTLED_DAYS:
            return True
        try:
            fixing = self._read(d)
        except BadPage:
            return False
        return not is_business_day(d) if fixing is None else fixing['session'].iloc[0] != 'first'

    def sync(self, start: date = FIRST_DAY, end: date | None = None, pause: float = 1.0,
             refetch_days: int = 0) -> int:
        """Download what ``[start, end]`` lacks; returns the number of pages stored.

        ``refetch_days`` asks again for the newest N calendar days even when they look complete.
        A bad page is logged, not stored, and asked for again by the next sync. Raises BadPage when
        nothing but bad pages came back, and the network error when BondSpot cannot be reached.
        """
        today = date.today()
        end = min(end or today, today)
        stored, asked, bad = 0, 0, []
        for d in _weekdays(start, end):
            if (end - d).days >= refetch_days and self._complete(d, today):
                continue
            if asked:
                time.sleep(pause)
            asked += 1
            page = self._fetch(d)
            try:
                fixing = parse_fixing(page.decode('utf-8', 'replace'), d.isoformat())
            except BadPage as e:
                log.warning('BondSpot page not stored: %s', e)
                bad.append(e)
                if len(bad) == asked >= 3:  # the site is down: do not walk the whole span
                    break
                continue
            if fixing is None and is_business_day(d) and (today - d).days < SETTLED_DAYS:
                continue  # not published yet
            self._store(d, page)
            stored += 1
            if stored % 100 == 0:
                log.info('stored %d pages, at %s', stored, d)
        if bad and len(bad) == asked:
            raise bad[-1]
        return stored

    def _store(self, d: date, page: bytes) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        part = self._path(d).with_suffix('.part')
        part.write_bytes(gzip.compress(page))
        part.replace(self._path(d))

    def panel(self, start: date | None = None, end: date | None = None) -> pd.DataFrame:
        """Stored fixings in ``[start, end]``: all instruments, one row per date and ISIN."""
        wanted = (d for d in self.days() if (start is None or d >= start) and (end is None or d <= end))
        frames = [f for f in map(self._read, wanted) if f is not None]
        if not frames:
            return pd.DataFrame(columns=[*COLUMNS.values(), 'date', 'session'])
        return pd.concat(frames, ignore_index=True)
