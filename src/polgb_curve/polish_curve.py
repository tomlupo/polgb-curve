"""One entry to the package: a data directory that fetches, fits and answers with yields.

    from polgb_curve import PolishCurve
    pl = PolishCurve('polgb-data')
    pl.update()                       # fetch what is missing, fit it, keep it in curves.csv
    pl.history().par([2, 5, 10])      # date x tenor, percent

A project with a store of its own skips ``update`` and asks for a span instead; nothing but the
download cache is written:

    pl.fetch(start, end)
    pl.series(start, end, tenors=(2, 5, 10), floater=True, continue_from=stored_level)

Callers never order the steps, name files in the directory or read coefficient columns.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import nbp
from .bondspot import FIRST_DAY, FixingArchive
from .engine import MODELS, build_curves
from .floaters import continue_index, discount_margins, dm_index
from .history import CurveHistory
from .reference import BondReference

log = logging.getLogger(__name__)
#: The floater margin's column in :meth:`PolishCurve.series`.
FLOATER_MARGIN = 'floater_margin'
#: A WZ coupon is set at its half-year period's start, off that day's curve.
FLOATER_LOOKBACK = timedelta(days=200)
#: Calendar days ``update`` always fits again.
RESTATE = timedelta(days=10)


def _day(d) -> date | None:
    return None if d is None else pd.Timestamp(d).date()


@dataclass
class Fit:
    """Curves of a span, each bond's pricing error, and the bonds left out or treated specially."""
    history: CurveHistory
    residuals: pd.DataFrame
    flags: pd.DataFrame


class PolishCurve:
    """The Polish government curve kept in one directory. Days are inclusive; yields are percent."""

    def __init__(self, data: Path | str = 'polgb-data', *, archive: FixingArchive | None = None,
                 reference: BondReference | None = None):
        self.data = Path(data)
        self.archive = archive or FixingArchive(self.data)
        self.reference = reference or BondReference(self.data)

    def fetch(self, start=None, end=None, *, pause: float = 1.0, refetch_days: int = 0) -> int:
        """Download the fixing pages ``[start, end]`` lacks (default: all history). Pages stored."""
        return self.archive.sync(_day(start) or FIRST_DAY, _day(end), pause=pause, refetch_days=refetch_days)

    def fit(self, start=None, end=None, *, models=MODELS, anchor: bool = False, progress=None) -> Fit:
        """Fit every downloaded day in ``[start, end]``; looks up new bonds, saves no curve.

        ``anchor`` pulls the short end toward the NBP reference rate.
        """
        return self._fit(self.archive.panel(_day(start), _day(end)), models, anchor, progress)

    def _fit(self, panel, models=MODELS, anchor=False, progress=None) -> Fit:
        table, residuals, flags = build_curves(panel, self.reference.terms(panel), models, log=progress,
                                               anchor=nbp.decisions(self.data) if anchor else None)
        return Fit(CurveHistory(table, next(iter(models))), residuals, flags)

    def series(self, start=None, end=None, *, tenors=(2, 5, 10), kind: str = 'par', floater: bool = False,
               continue_from: pd.Series | None = None) -> pd.DataFrame:
        """Yields of the downloaded days in ``[start, end]``, in percent, one column per tenor ('10Y').

        ``kind``: 'par' (constant-maturity par yield) or 'zero' (continuously compounded).
        ``floater`` adds ``floater_margin``, the chained WZ / NZ discount-margin index; pass the
        levels you stored earlier as ``continue_from`` and the new ones join them (NaN when they
        share no day before ``start``).
        """
        if kind not in ('par', 'zero'):
            raise ValueError("kind is 'par' or 'zero'")
        start, end = _day(start) or FIRST_DAY, _day(end)
        first = start - FLOATER_LOOKBACK if floater else start
        panel = self.archive.panel(first, end)
        history = self._fit(panel, {'NSS': MODELS['NSS']}).history
        out = getattr(history.between(start, end), kind)(tenors)
        out.columns = [f'{t}Y' for t in tenors]
        out.index.name = 'date'
        if floater:
            index = dm_index(discount_margins(panel, history)) * 100
            level = continue_index(index, continue_from, start)
            if level.empty and len(index):
                log.warning('floater margin: no stored day before %s to continue from', start)
            out[FLOATER_MARGIN] = level.reindex(out.index).astype(float)
        return out

    # --- the directory's own store ------------------------------------------------------

    @property
    def _curves(self) -> Path:
        return self.data / 'curves' / 'curves.csv'

    def history(self, model: str = 'NSS') -> CurveHistory:
        """Every curve saved by ``update`` or ``save``."""
        if not self._curves.exists():
            raise FileNotFoundError(f'{self._curves}: no curves saved yet; run update() or `polgb-curve build`')
        return CurveHistory.read(self._curves, model)

    def save(self, fit: Fit, *, replace: bool = False) -> CurveHistory:
        """Keep a fit: its dates replace the saved ones, or with ``replace`` everything saved."""
        merge = self._curves.exists() and not replace
        history = self.history().merge(fit.history) if merge else fit.history
        history.write(self._curves)
        days = fit.history.table.date.unique()
        for name, new in (('residuals', fit.residuals), ('flags', fit.flags)):
            path = self._curves.with_name(f'{name}.csv')
            if merge and path.exists():
                old = pd.read_csv(path, parse_dates=['date'])
                parts = [t for t in (old[~old.date.isin(days)], new.assign(date=pd.to_datetime(new['date']))) if len(t)]
                new = pd.concat(parts).sort_values('date', kind='stable') if parts else old.iloc[:0]
            new.round(dict.fromkeys(new.select_dtypes('number'), 6)).to_csv(path, index=False)
        return history

    def update(self, start=None, *, pause: float = 1.0) -> CurveHistory:
        """Fetch, fit and save the newest days; returns the whole saved history.

        Goes back ten days, or to the last saved curve when that is older. ``start`` goes further
        back (``FIRST_DAY`` for everything, about 5,700 pages the first time).
        """
        start = _day(start)
        if start is None:
            start = date.today() - RESTATE
            if self._curves.exists() and len(h := self.history()):
                start = min(start, h.dates[-1].date())
        self.fetch(start, pause=pause, refetch_days=7)
        return self.save(self.fit(start))
