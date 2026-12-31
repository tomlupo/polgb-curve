from datetime import date, timedelta

import pytest

from polgb_curve import bondspot
from polgb_curve.bondspot import BadPage, FixingArchive, parse_fixing

PAGE = """<html><body><h2>FIXING DRUGI SPW, Data: 2026-12-11</h2>
<table><tr><th>LP</th><th>Nazwa</th><th>ISIN</th><th>Cena K</th><th>Cena S</th><th>Rent.K</th><th>Rent.S</th><th>Cena fix</th><th>Rent fix</th></tr>
<tr><td>1</td><td>PS0728</td><td>PL0000115192</td><td>104,90</td><td>105,05</td><td>4,25</td><td>4,15</td><td>104,98</td><td>4,20</td></tr>
<tr><td>2</td><td>WZ1128</td><td>PL0000000001</td><td>101,00</td><td>100,50</td><td></td><td></td><td>100,80</td><td></td></tr>
</table></body></html>"""


def test_parse_fixing_reads_second_session_and_nulls_crossed_quotes():
    df = parse_fixing(PAGE, '2026-12-11')
    assert df.session.eq('second').all()
    assert df.fix_price.tolist() == [104.98, 100.80]
    assert df.loc[1, ['bid_price', 'ask_price']].isna().all()


def test_page_without_fixing_returns_none():
    assert parse_fixing(EMPTY, '2026-12-12') is None


EMPTY = '<html><body>BondSpot - Fixing obligacji</body></html>'
DOWN = '<html><body>Przerwa techniczna</body></html>'
FRI = date(2026, 12, 11)


def page(d, heading='FIXING DRUGI SPW'):
    return PAGE.replace('2026-12-11', d.isoformat()).replace('FIXING DRUGI SPW', heading)


@pytest.fixture
def site(monkeypatch, tmp_path):
    """An archive on a stand-in site: ``site.pages`` by day (default: that day's fixing), ``site.asked``."""
    class Site:
        pages, asked, today = {}, [], FRI

        def fetch(self, d):
            self.asked.append(d)
            return self.pages.get(d, page(d)).encode()

    class Today(date):
        @classmethod
        def today(cls):
            return s.today

    s = Site()
    s.pages, s.asked = {}, []
    monkeypatch.setattr(bondspot, 'date', Today)
    s.archive = FixingArchive(tmp_path, fetch=s.fetch)
    s.sync = lambda start=FRI - timedelta(days=4), **k: s.archive.sync(start, FRI, pause=0, **k)
    return s


def test_sync_downloads_each_day_once(site):
    assert site.sync() == 5
    assert site.sync() == 0 and len(site.asked) == 5
    assert site.archive.panel().date.nunique() == 5
    assert site.sync(refetch_days=2) == 2


def test_a_fixing_not_published_yet_is_asked_for_again(site):
    site.pages[FRI] = EMPTY
    assert site.sync() == 4
    del site.pages[FRI]
    assert site.sync() == 1
    assert site.archive.days()[-1] == FRI


def test_a_day_without_a_fixing_is_settled_after_a_week(site):
    site.pages[FRI] = EMPTY
    site.today = FRI + timedelta(days=7)
    assert site.sync() == 5 and site.sync() == 0


def test_a_first_session_is_replaced_by_the_second(site):
    site.pages[FRI] = page(FRI, 'FIXING PIERWSZY SPW')
    site.sync()
    assert site.archive.panel(FRI).session.eq('first').all()
    del site.pages[FRI]
    assert site.sync() == 1
    assert site.archive.panel(FRI).session.eq('second').all()


@pytest.mark.parametrize('bad', [DOWN, PAGE.replace('2026-12-11', '2026-12-09'), ''])
def test_a_wrong_page_is_never_stored_and_the_other_days_are(site, bad):
    site.pages[FRI] = bad
    assert site.sync() == 4
    assert FRI not in site.archive.days() and site.archive.panel().date.nunique() == 4
    del site.pages[FRI]
    assert site.sync() == 1


def test_a_site_that_is_down_raises_without_walking_the_span(site):
    site.pages = {FRI - timedelta(days=k): DOWN for k in range(400)}
    with pytest.raises(BadPage):
        site.sync(FRI - timedelta(days=300))
    assert len(site.asked) == 3 and site.archive.days() == []


def test_a_cut_connection_is_retried(monkeypatch):
    from http.client import IncompleteRead
    calls = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self):
            calls.append(1)
            if len(calls) == 1:
                raise IncompleteRead(b'')
            return b'ok'

    monkeypatch.setattr(bondspot, 'urlopen', lambda *a, **k: Response())
    monkeypatch.setattr(bondspot.time, 'sleep', lambda s: None)
    assert bondspot.fetch_fixing(FRI) == b'ok'


def test_a_damaged_file_names_itself(site):
    site.sync()
    path = site.archive.root / '20261211.html.gz'
    path.write_bytes(path.read_bytes()[:20])
    with pytest.raises(BadPage, match='20261211'):
        site.archive.panel()
