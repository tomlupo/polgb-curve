"""polgb-curve fetch | reference | build | daily | series | compare | factors | vols | termpremium | tbsp"""
import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from . import returns, tbsp, termpremium, yieldcartography
from .bondspot import FIRST_DAY
from .polish_curve import PolishCurve


def _tenors(s):
    return tuple(int(t) for t in s.split(','))


def _parser():
    p = argparse.ArgumentParser(prog='polgb-curve', description=__doc__)
    p.add_argument('--data', type=Path, default=Path('polgb-data'), help='cache/output directory (default ./polgb-data)')
    sub = p.add_subparsers(dest='cmd', required=True)
    day = date.fromisoformat
    f = sub.add_parser('fetch', help='download BondSpot fixing pages not yet cached')
    f.add_argument('--start', type=day, default=FIRST_DAY)
    f.add_argument('--end', type=day)
    f.add_argument('--pause', type=float, default=1.0)
    r = sub.add_parser('reference', help='rebuild the bond reference: OpenFIGI + inference check')
    r.add_argument('--no-openfigi', action='store_true')
    b = sub.add_parser('build', help='fit curves for cached dates')
    b.add_argument('--start', type=day)
    b.add_argument('--end', type=day)
    b.add_argument('--anchor', action='store_true', help='anchor the short end to the NBP reference rate')
    sub.add_parser('daily', help='fetch the newest days, refit them and merge into curves.csv')
    s = sub.add_parser('series', help='saved yields as CSV on stdout, for any other program')
    s.add_argument('--start', type=day)
    s.add_argument('--end', type=day)
    s.add_argument('--tenors', type=_tenors, default=(2, 5, 10), help='whole years, e.g. 2,5,10')
    s.add_argument('--kind', choices=['par', 'zero'], default='par')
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
    return p


def _out(pl: PolishCurve, name: str) -> Path:
    out = pl.data / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def main(argv=None):
    a = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stderr)
    pl = PolishCurve(a.data)

    if a.cmd == 'fetch':
        print(f'stored {pl.fetch(a.start, a.end, pause=a.pause)} pages')
    elif a.cmd == 'reference':
        if a.no_openfigi:
            pl.reference = type(pl.reference)(pl.data, use_openfigi=False)
        ref = pl.reference.terms(pl.archive.panel(), rebuild=True)
        print(ref.source.value_counts().to_string(), '\n', ref.coupon_check.value_counts().to_string())
    elif a.cmd == 'build':
        pl.save(pl.fit(a.start, a.end, anchor=a.anchor, progress=print), replace=not (a.start or a.end))
        print(f'wrote {pl.data / "curves"}')
    elif a.cmd == 'daily':
        h = pl.update()
        last = h.par((2, 5, 10)).tail(5)
        print(h.fits.loc[last.index, ['n_bonds', 'rmse_bp']].join(last).round(3).to_string())
    elif a.cmd == 'series':
        h = pl.history().between(a.start, a.end)
        out = getattr(h, a.kind)(a.tenors)
        out.columns = [f'{t}Y' for t in a.tenors]
        out.to_csv(sys.stdout, float_format='%.4f', lineterminator='\n')
    elif a.cmd == 'compare':
        if not a.offline:
            yieldcartography.fetch(pl.data)
        daily_df, summary = yieldcartography.compare(pl.history(), yieldcartography.load(pl.data), a.model)
        out = _out(pl, 'compare')
        daily_df.to_csv(out / 'yieldcartography_daily.csv', index=False, float_format='%.6f')
        summary.round(4).to_csv(out / 'yieldcartography_summary.csv', index=False)
        print(summary.round(3).to_string(index=False))
    elif a.cmd == 'factors':
        h, out = pl.history(), _out(pl, 'factors')
        for kind in ('par', 'zero'):
            returns.factor_returns(h, kind=kind).to_csv(out / f'{kind}_returns.csv', float_format='%.8f')
        dec = pd.concat([returns.zero_decomposition(h, n) for n in returns.TENORS])
        dec.to_csv(out / 'zero_decomposition_bp.csv', float_format='%.4f')
        print(f'wrote {out}')
    elif a.cmd == 'vols':
        v = returns.realised_vols(pl.history())
        v.round(2).to_csv(_out(pl, 'curves') / 'realised_vols_bp.csv')
        print(v.round(1).to_string())
    elif a.cmd == 'termpremium':
        z = returns.monthly_zeros(pl.history(), maturities_m=range(1, 121))
        out = _out(pl, 'termpremium')
        for name, bc in (('acm', False), ('brw', True)):
            _, res = termpremium.fit(z, K=a.factors, bias_correct=bc, n_boot=a.boot)
            res.loc[:, (slice(None), [12, 24, 36, 60, 84, 120])].to_csv(out / f'{name}.csv', float_format='%.4f')
            print(name, 'latest 10y term premium (%):', round(float(res['term_premium'][120].iloc[-1]), 3))
    elif a.cmd == 'tbsp':
        ports, panel = tbsp.portfolios(pl.data, refresh=a.refresh), pl.archive.panel()
        ref, h, out = pl.reference.terms(panel), pl.history(), _out(pl, 'tbsp')
        krd = []
        for idx in sorted(set(ports['index']) - {'GPWB-BWZ'}):  # BWZ: floaters, no fixed cash flows to discount
            tbsp.replicate(panel, ref, ports, idx).to_csv(out / f'replica_{idx}.csv', index=False, float_format='%.6f')
            krd.append(tbsp.monthly_key_rate_durations(ports, ref, h, idx))
        pd.concat(krd).to_csv(out / 'key_rate_durations.csv', index=False, float_format='%.4f')
        print(f'wrote {out}')


if __name__ == '__main__':
    main()
