"""The fitted curves of many days: read a curve, a yield table or a month-end from one object.

``build_curves`` gives a table (one row per date and model). ``CurveHistory`` is that table seen
as curves: consumers ask it for a day's curve or for par / zero yields at any tenor, and never
read coefficient columns, filter on ``status`` or know the decay constants.
"""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import MODELS, Curve


class CurveHistory:
    """Curves of one model by date. ``table`` keeps every model's rows and the fit diagnostics."""

    def __init__(self, table: pd.DataFrame, model: str = 'NSS'):
        if model not in MODELS:
            raise ValueError(f'unknown model {model!r}; one of {sorted(MODELS)}')
        table = table.copy()
        if 'date' not in table:
            table = pd.DataFrame({'date': [], 'model': [], 'status': []})
        table['date'] = pd.to_datetime(table['date'])
        self.table = table.sort_values('date', kind='stable').reset_index(drop=True)
        self.model = model

    @classmethod
    def of(cls, curves: CurveHistory | pd.DataFrame, model: str = 'NSS') -> CurveHistory:
        """A history from a history or from ``build_curves``' table (or curves.csv read back)."""
        return curves.using(model) if isinstance(curves, cls) else cls(curves, model)

    def using(self, model: str) -> CurveHistory:
        return self if model == self.model else type(self)(self.table, model)

    # --- storage ------------------------------------------------------------------------

    @classmethod
    def read(cls, path: Path | str, model: str = 'NSS') -> CurveHistory:
        return cls(pd.read_csv(path), model)

    def write(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(path, index=False, float_format='%.10g', date_format='%Y-%m-%d')
        return path

    def merge(self, newer: CurveHistory) -> CurveHistory:
        """This history with every date of ``newer`` replaced by it."""
        old = self.table[~self.table.date.isin(newer.table.date.unique())]
        parts = [t for t in (old, newer.table) if len(t)]
        return type(self)(pd.concat(parts, ignore_index=True) if parts else self.table, self.model)

    # --- curves -------------------------------------------------------------------------

    @property
    def fits(self) -> pd.DataFrame:
        """This model's successful fits, one row per date, with their diagnostics."""
        t = self.table
        return t[(t.model == self.model) & (t.status == 'ok')].set_index('date')

    @cached_property
    def curves(self) -> pd.Series:
        """``date -> Curve``, ascending."""
        ok = self.fits
        if ok.empty:
            return pd.Series([], index=pd.DatetimeIndex([], name='date'), dtype=object)
        taus = MODELS[self.model]
        n = 2 + len(taus)
        beta = ok[[f'beta{i}' for i in range(n)]].to_numpy(float)
        # A stored fit keeps the decay constants it was made with; older files have none.
        own = [f'tau{i}' for i in range(len(taus))]
        tau = ok[own].astype(float).fillna(dict(zip(own, taus))).to_numpy() if set(own) <= set(ok) \
            else np.tile(taus, (len(ok), 1))
        return pd.Series([Curve(b, tuple(t)) for b, t in zip(beta, tau)], index=ok.index)

    def __len__(self) -> int:
        return len(self.curves)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.curves.index)

    def on(self, day) -> Curve | None:
        """The curve fitted on ``day``, or None."""
        return self.curves.get(pd.Timestamp(day))

    def asof(self, day) -> Curve | None:
        """The newest curve on or before ``day``, or None."""
        i = self.dates.searchsorted(pd.Timestamp(day), side='right') - 1
        return self.curves.iloc[i] if i >= 0 else None

    def between(self, start=None, end=None) -> CurveHistory:
        """The dates in ``[start, end]``."""
        d = self.table.date
        keep = pd.Series(True, index=d.index)
        if start is not None:
            keep &= d >= pd.Timestamp(start)
        if end is not None:
            keep &= d <= pd.Timestamp(end)
        return type(self)(self.table[keep], self.model)

    def month_ends(self) -> pd.Series:
        """``date -> Curve`` of each month's last fitted date."""
        c = self.curves
        return c.groupby(c.index.to_period('M')).tail(1)

    # --- yields -------------------------------------------------------------------------

    def par(self, tenors=(1, 2, 3, 5, 7, 10)) -> pd.DataFrame:
        """``date x tenor`` annual-pay par yields in percent (whole years)."""
        return pd.DataFrame([[c.par(t) * 100 for t in tenors] for c in self.curves], index=self.dates,
                            columns=list(tenors), dtype=float)

    def zero(self, tenors=(1, 2, 3, 5, 7, 10)) -> pd.DataFrame:
        """``date x tenor`` continuously compounded zero yields in percent (any maturity in years)."""
        return pd.DataFrame([c.zero(list(tenors)) * 100 for c in self.curves], index=self.dates,
                            columns=list(tenors), dtype=float)
