"""polgb-curve fetch | reference | build | daily | compare"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import yieldcartography
from .bondspot import FIRST_DAY, load_panel, sync
from .engine import build_curves
from .reference import NOMINAL, build_reference


def _date(s):
    return date.fromisoformat(s)


def _reference(data: Path, panel: pd.DataFrame, use_openfigi=True, refresh=False) -> pd.DataFrame:
    path = data / 'reference.csv'
    if path.exists() and not refresh:
        ref = pd.read_csv(path)
        wanted = set(panel.loc[panel['series'].str.fullmatch(NOMINAL), 'isin'])
        if wanted <= set(ref['isin']):
            return ref
    ref = build_reference(load_panel(data), data, use_openfigi)
    ref.to_csv(path, index=False)
    return ref


def _write_curves(data: Path, curves, resid, flags, merge=False):
    out = data / 'curves'
    out.mkdir(parents=True, exist_ok=True)
    for name, df in [('curves', curves), ('residuals', resid), ('flags', flags)]:
        path = out / f'{name}.csv'
        if merge and path.exists() and len(df):
            old = pd.read_csv(path, parse_dates=['date'])
            df = df.assign(date=pd.to_datetime(df.date))
            df = pd.concat([old[~old.date.isin(df.date.unique())], df]).sort_values('date')
        df.round(6).to_csv(path, index=False)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog='polgb-curve', description=__doc__)
    p.add_argument('--data', type=Path, default=Path('polgb-data'), help='cache/output directory (default ./polgb-data)')
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fetch', help='download BondSpot fixing pages not yet cached')
    f.add_argument('--start', type=_date, default=FIRST_DAY)
    f.add_argument('--end', type=_date)
    f.add_argument('--pause', type=float, default=1.0)
    r = sub.add_parser('reference', help='(re)build bond reference: OpenFIGI + inference check')
    r.add_argument('--no-openfigi', action='store_true')
    b = sub.add_parser('build', help='fit curves for cached dates')
    b.add_argument('--start', type=_date)
    b.add_argument('--end', type=_date)
    sub.add_parser('daily', help='fetch the last 10 days, refit them and merge into curves.csv')
    c = sub.add_parser('compare', help='compare curves.csv with YieldCartography (personal/academic use only)')
    c.add_argument('--offline', action='store_true', help='use the cached YieldCartography JSON')
    c.add_argument('--model', default='NSS', choices=['NSS', 'NS'])
    a = p.parse_args(argv)

    if a.cmd == 'fetch':
        print(f'fetched {sync(a.data, a.start, a.end, a.pause)} pages')
    elif a.cmd == 'reference':
        ref = _reference(a.data, load_panel(a.data), not a.no_openfigi, refresh=True)
        print(ref.source.value_counts().to_string(), '\n', ref.coupon_check.value_counts().to_string())
    elif a.cmd == 'build':
        panel = load_panel(a.data, a.start, a.end)
        out = _write_curves(a.data, *build_curves(panel, _reference(a.data, panel), log=print), merge=bool(a.start or a.end))
        print(f'wrote {out}')
    elif a.cmd == 'daily':
        start = date.today() - timedelta(days=10)
        sync(a.data, start, refetch_days=7)
        panel = load_panel(a.data, start)
        curves, resid, flags = build_curves(panel, _reference(a.data, panel))
        _write_curves(a.data, curves, resid, flags, merge=True)
        ok = curves[(curves.model == 'NSS') & (curves.status == 'ok')]
        print(ok[['date', 'n_bonds', 'rmse_bp', 'par_2y', 'par_5y', 'par_10y']].tail(5).round(3).to_string(index=False))
    elif a.cmd == 'compare':
        if not a.offline:
            yieldcartography.fetch(a.data)
        curves = pd.read_csv(a.data / 'curves' / 'curves.csv')
        daily_df, summary = yieldcartography.compare(curves, yieldcartography.load(a.data), a.model)
        out = a.data / 'compare'
        out.mkdir(parents=True, exist_ok=True)
        daily_df.to_csv(out / 'yieldcartography_daily.csv', index=False, float_format='%.6f')
        summary.round(4).to_csv(out / 'yieldcartography_summary.csv', index=False)
        print(summary.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
