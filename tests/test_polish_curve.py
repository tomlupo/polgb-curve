"""The entry other projects use, end to end on a stand-in BondSpot site and OpenFIGI."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from test_engine import TRUE, _market

from polgb_curve import FLOATER_MARGIN, PolishCurve, bondspot, cli
from polgb_curve.bondspot import FixingArchive
from polgb_curve.reference import BondReference

START, END = date(2026, 11, 30), date(2026, 12, 11)
FLOATERS = [('WZ1129', 'PL0000000901', 100.2), ('WZ1131', 'PL0000000902', 99.4), ('NZ0331', 'PL0000000903', 99.0)]


def _page(d):
    cells = 'series isin bid_price ask_price b a fix_price ytm_pct'.split()
    rows = _market(d)[0].assign(b=np.nan, a=np.nan)
    drift = (d - START).days / 100
    floaters = pd.DataFrame([dict(series=s, isin=i, fix_price=p - drift, bid_price=p - drift, ask_price=p - drift)
                             for s, i, p in FLOATERS])
    table = pd.concat([rows, floaters])[cells].rename(columns=dict(zip(cells, bondspot.COLUMNS)))
    body = table.to_html(index=False, float_format=lambda v: f'{v:.6f}'.replace('.', ','), na_rep='')
    return f'<html><body>Fixing obligacji <h2>FIXING DRUGI SPW, Data: {d}</h2>{body}</body></html>'.encode()


def _figi(isins, cache):
    ref = _market()[1].reindex(isins).dropna()
    return ref.rename(columns=dict(coupon_pct='figi_coupon', maturity='figi_maturity'))


@pytest.fixture
def pl(tmp_path, monkeypatch):
    class Today(date):
        @classmethod
        def today(cls):
            return END

    monkeypatch.setattr(bondspot, 'date', Today)
    monkeypatch.setattr('polgb_curve.polish_curve.date', Today)
    return PolishCurve(tmp_path, archive=FixingArchive(tmp_path, _page), reference=BondReference(tmp_path, _figi))


def test_a_project_with_its_own_store_asks_for_a_span(pl):
    assert pl.fetch(START, END, pause=0) == 10
    out = pl.series('2026-12-07', END, tenors=(2, 5, 10))
    assert list(out.columns) == ['2Y', '5Y', '10Y'] and len(out) == 5
    assert out['10Y'].to_numpy() == pytest.approx(TRUE.par(10) * 100, abs=0.05)
    assert not (pl.data / 'curves').exists()  # nothing but the download cache is written


def test_the_floater_margin_joins_what_was_stored(pl):
    pl.fetch(START, END, pause=0)
    whole = pl.series(START, END, floater=True)[FLOATER_MARGIN]
    assert whole.notna().all() and whole.is_monotonic_increasing  # prices fall, margins rise
    stored = whole[:'2026-12-04'] + 1
    later = pl.series('2026-12-07', END, floater=True, continue_from=stored)[FLOATER_MARGIN]
    assert later.to_numpy() == pytest.approx(whole['2026-12-07':].to_numpy() + 1)
    lost = pl.series('2026-12-07', END, floater=True, continue_from=pd.Series([1.0], [pd.Timestamp('2020-01-02')]))
    assert lost[FLOATER_MARGIN].isna().all() and lost['10Y'].notna().all()


def test_update_keeps_its_own_history(pl):
    h = pl.update(START, pause=0)
    assert len(h) == 10
    before = (pl.data / 'curves' / 'curves.csv').read_text()
    assert len(pl.update(pause=0)) == 10 and (pl.data / 'curves' / 'curves.csv').read_text() == before
    assert len(pl.history('NS')) == 10


def test_update_goes_back_to_the_last_saved_curve(pl):
    pl.fetch(START, START, pause=0)
    pl.save(pl.fit())
    pl.archive._path(date(2026, 12, 1)).unlink(missing_ok=True)
    assert len(pl.update(pause=0)) == 10  # 11 days on: the ten-day window alone would miss 30 Nov


def test_a_new_bond_does_not_stop_the_curve(pl):
    """One session old and unknown to OpenFIGI: skipped and flagged, then used once it is known."""
    new = _market()[1].index[4]
    pl.reference = BondReference(pl.data, lambda isins, cache: _figi(isins, cache).drop(index=new, errors='ignore'))
    pl.fetch(END, END, pause=0)
    fit = pl.fit()
    assert len(fit.history) == 1 and fit.flags.flag.tolist() == ['no_reference']
    pl.reference = BondReference(pl.data, _figi)
    assert pl.fit().flags.empty


def test_an_empty_span_is_an_empty_answer(pl):
    out = pl.series('2020-01-01', '2020-02-01', floater=True)
    assert out.empty and list(out.columns) == ['2Y', '5Y', '10Y', FLOATER_MARGIN]


def test_history_before_any_update_says_what_to_run(pl):
    with pytest.raises(FileNotFoundError, match='update'):
        pl.history()


def test_the_series_command_prints_csv(pl, capsys):
    pl.update(START, pause=0)
    cli.main(['--data', str(pl.data), 'series', '--start', str(END - timedelta(days=1)), '--tenors', '3,10'])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == 'date,3Y,10Y' and len(lines) == 3 and lines[-1].startswith('2026-12-11,')


@pytest.mark.parametrize('cmd', [['build'], ['build', '--start', '2026-12-07'], ['factors'], ['vols'], ['reference']])
def test_the_commands_run_on_the_directory(pl, cmd, monkeypatch):
    pl.update(START, pause=0)
    monkeypatch.setattr(cli, 'PolishCurve', lambda data: pl)
    cli.main(['--data', str(pl.data), *cmd])
    assert len(pl.history()) == 10
