"""polgb-curve fetch | reference | build | daily | compare | factors | vols | termpremium | tbsp"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import nbp, returns, tbsp, termpremium, yieldcartography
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
    b.add_argument('--anchor', action='store_true', help='anchor the short end to the NBP reference rate')
    sub.add_parser('daily', help='fetch the last 10 days, refit them and merge into curves.csv')
    c = sub.add_parser('compare', help='compare curves.csv with YieldCartography (personal/academic use only)')
    c.add_argument('--offline', action='store_true', help='use the cached YieldCartography JSON')
    c.add_argument('--model', default='NSS', choices=['NSS', 'NS'])
    sub.add_parser('factors', help='daily key-rate return factors (par and zero) and zero return decomposition')
    sub.add_parser('vols', help='realised normal vols of month-end zero yields')
    t = sub.add_parser('termpremium', help='ACM term premium, OLS and BRW bias-corrected')
    t.add_argument('--factors', type=int, default=5)
    t.add_argument('--boot', type=int, default=200)
    x = sub.add_parser('tbsp', help='TBSP family portfolios, daily replicas and month-end key-rate durations')
    x.add_argument('--refresh', action='store_true', help='re-download the portfolio history')
    a = p.parse_args(argv)

    if a.cmd == 'fetch':
        print(f'fetched {sync(a.data, a.start, a.end, a.pause)} pages')
    elif a.cmd == 'reference':
        ref = _reference(a.data, load_panel(a.data), not a.no_openfigi, refresh=True)
        print(ref.source.value_counts().to_string(), '\n', ref.coupon_check.value_counts().to_string())
    elif a.cmd == 'build':
        panel = load_panel(a.data, a.start, a.end)
        anchor = nbp.load(a.data) if a.anchor and (a.data / 'nbp_reference_rate.csv').exists() else None
        if a.anchor and anchor is None:
            nbp.fetch(a.data)
            anchor = nbp.load(a.data)
        out = _write_curves(a.data, *build_curves(panel, _reference(a.data, panel), log=print, anchor=anchor),
                            merge=bool(a.start or a.end))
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
    elif a.cmd == 'factors':
        curves = pd.read_csv(a.data / 'curves' / 'curves.csv')
        out = a.data / 'factors'
        out.mkdir(parents=True, exist_ok=True)
        for kind in ('par', 'zero'):
            returns.factor_returns(curves, kind=kind).to_csv(out / f'{kind}_returns.csv', float_format='%.8f')
        dec = pd.concat([returns.zero_decomposition(curves, n) for n in returns.TENORS])
        dec.to_csv(out / 'zero_decomposition_bp.csv', float_format='%.4f')
        print(f'wrote {out}')
    elif a.cmd == 'vols':
        v = returns.realised_vols(pd.read_csv(a.data / 'curves' / 'curves.csv'))
        v.round(2).to_csv(a.data / 'curves' / 'realised_vols_bp.csv')
        print(v.round(1).to_string())
    elif a.cmd == 'termpremium':
        z = returns.monthly_zeros(pd.read_csv(a.data / 'curves' / 'curves.csv'), maturities_m=range(1, 121))
        out = a.data / 'termpremium'
        out.mkdir(parents=True, exist_ok=True)
        for name, bc in (('acm', False), ('brw', True)):
            _, res = termpremium.fit(z, K=a.factors, bias_correct=bc, n_boot=a.boot)
            keep = [m for m in (12, 24, 36, 60, 84, 120)]
            res.loc[:, (slice(None), keep)].to_csv(out / f'{name}.csv', float_format='%.4f')
            print(name, 'latest 10y term premium (%):', round(float(res['term_premium'][120].iloc[-1]), 3))
    elif a.cmd == 'tbsp':
        ports = tbsp.portfolios(a.data, refresh=a.refresh)
        panel = load_panel(a.data)
        ref = _reference(a.data, panel)
        out = a.data / 'tbsp'
        cs = returns.curves_by_date(pd.read_csv(a.data / 'curves' / 'curves.csv'))
        me = cs.groupby(cs.index.to_period('M')).tail(1)
        krd = []
        for idx in sorted(ports['index'].unique()):
            if idx == 'GPWB-BWZ':  # floating-rate bonds: no fixed cash flows to discount
                continue
            rep = tbsp.replicate(panel, ref, ports, idx)
            rep.to_csv(out / f'replica_{idx}.csv', index=False, float_format='%.6f')
            p = ports[ports['index'] == idx]
            for d, c in me.items():
                eff = p.effective[p.effective <= d]
                if eff.empty:
                    continue
                h = p[p.effective == eff.max()].set_index('isin').n_bonds
                flows, w = tbsp.portfolio_cashflows(h, ref, d.date())
                if flows:
                    krd.append({'index': idx, 'date': d, **tbsp.key_rate_durations(flows, w, c).to_dict()})
        pd.DataFrame(krd).to_csv(out / 'key_rate_durations.csv', index=False, float_format='%.4f')
        print(f'wrote {out}')


if __name__ == '__main__':
    main()
