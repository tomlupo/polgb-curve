# polgb-curve

Polish government bond (POLGB) yield curve from public BondSpot fixings: a fetcher, a bond
reference builder and a price-fitted Nelson–Siegel–Svensson discount-curve engine.

**Code only.** This repository contains no market data. The tools download BondSpot fixing pages
and OpenFIGI reference data to your machine, for your own use. Check the terms of each source
before redistributing anything you fetch.

## What it builds

Every BondSpot fixing day (from 26 Nov 2004), the nominal fixed-coupon and zero-coupon bonds
(series `PS`, `DS`, `WS`, `OK`; floaters and inflation-linked bonds are excluded) are priced
off one discount curve:

- every coupon and principal is discounted with the curve;
- the coefficients are chosen to match **dirty prices** (fixing clean price + accrued interest),
  each bond weighted by its bid–ask width (2 bp yield floor);
- decay constants are fixed (NSS τ = 1, 4; NS τ = 2), so day-to-day changes come from prices,
  not from the optimiser jumping between shapes.

From each fitted curve: continuously compounded **zero rates**, annual-pay **par yields** (a
constant-maturity yield) for 1, 2, 3, 5, 7 and 10 years, forwards, and per-bond residuals.

Conventions: settlement T+2 on the KDPW calendar (Polish holidays, Good Friday, 31 Dec),
ACT/365F curve time, annual coupons on the maturity anniversary, payments on the following
business day. The engine checks itself against BondSpot every day: each bond's own fixing
yield implies an accrued interest, and a bond whose implied accrual disagrees with the
regular schedule by more than 0.05 per 100 is treated as ex-coupon if that reconciles it, or
left out of the fit and listed in `flags.csv`.

## Reference data

Coupon and maturity per ISIN come from [OpenFIGI](https://www.openfigi.com/) tickers
(`POLGB 5.75 04/25/29`), which also cover matured bonds. Independently, the coupon and
maturity day are inferred from BondSpot's own price/yield pairs; `reference.csv` records both
and whether they agree.

## Usage

```bash
pip install git+https://github.com/tomlupo/polgb-curve
polgb-curve fetch                 # full history, about 5,700 pages at 1 req/s; resumable
polgb-curve reference             # OpenFIGI + inference check -> polgb-data/reference.csv
polgb-curve build                 # -> polgb-data/curves/{curves,residuals,flags}.csv
polgb-curve daily                 # refetch the newest days, refit, merge into curves.csv
polgb-curve series                # print saved yields as CSV (--start --end --tenors --kind)
polgb-curve compare               # optional: check against YieldCartography (see below)
polgb-curve factors               # daily key-rate return factors + zero return decomposition
polgb-curve vols                  # realised normal vols of the zero curve
polgb-curve termpremium           # ACM term premium, OLS and BRW bias-corrected
polgb-curve tbsp                  # TBSP family portfolios, replicas, key-rate durations (pip install polgb-curve[tbsp])
```

`build --anchor` pulls the instantaneous short rate toward the NBP reference rate (one soft
pseudo-observation, 25 bp ≈ one half-spread price miss). It is off by default: when the
market prices cuts, short bills sit well below the reference rate and the anchor fights them.

All files go under `--data` (default `./polgb-data`).

## Use it from another project

Pin a tag, then talk to one object, `PolishCurve`: a directory that fetches, fits and answers.

```bash
pip install "polgb-curve @ git+https://github.com/tomlupo/polgb-curve@v0.4.0"
```

**The package keeps the history** (the simplest way):

```python
from polgb_curve import PolishCurve

pl = PolishCurve('polgb-data')
pl.update()                          # run daily: fetch what is missing, fit, save
h = pl.history()                     # every saved curve
h.par([2, 5, 10])                    # date x tenor, percent
h.on('2026-12-11').zero([0.5, 7.5])  # one day's Curve, decimal: zero, discount, forward, par
```

The first time, `pl.update(start='2004-11-26')` builds everything (about 5,700 pages at 1 req/s).

**Your project has its own store**: ask for a span. Only the download cache is written.

```python
pl.fetch(start, end)                 # days are inclusive
pl.series(start, end, tenors=(2, 5, 10), floater=True, continue_from=stored_margin)
# date | 2Y | 5Y | 10Y | floater_margin      (percent)
```

`continue_from` takes the `floater_margin` levels you stored before, so the chained index joins
them; the column is NaN when they share no day before `start`.

**Not Python**: `polgb-curve series --start 2026-01-01 --tenors 2,5,10` prints the saved yields as CSV.

What you can rely on:

- a day BondSpot has not published yet, or answers with a wrong page, is absent, never wrong, and
  is asked for again next time;
- a new bond OpenFIGI does not know yet is priced from terms inferred from its own quotes, or
  left out and flagged `no_reference` until there are three of them; it never stops the curve;
- a network failure or a site that serves only wrong pages raises.

In tests, pass `FixingArchive(data, fetch=...)` and `BondReference(data, lookup=...)` to stay off
the network. The words used here are defined in [GLOSSARY.md](GLOSSARY.md).

Upgrading from 0.3: `sync` / `load_panel` are now `PolishCurve.fetch` and `FixingArchive.panel`,
`build_reference` + `build_curves` are `PolishCurve.fit`, and a curves table is a `CurveHistory`.
The data directory is unchanged.

## Output columns (`curves.csv`)

`date, model (NSS|NS), n_bonds, max_maturity, status, rmse_bp, long_rmse_bp,
zero_{1,2,3,5,7,10}y, par_{1,2,3,5,7,10}y, beta0..beta3, tau0, tau1` — rates in percent, betas
decimal. Read it with `CurveHistory.read`, not by column.

## Analytics

- **Key-rate return factors** (`factors/par_returns.csv`, `zero_returns.csv`): the
  fixing-to-fixing return of a synthetic 1/2/3/5/7/10-year par (or zero-coupon) bond, bought
  on one curve and repriced on the next. Unlike yield changes they carry carry and
  roll-down, so regressing a fund's returns on them gives key-rate durations and an
  attribution in money. `zero_decomposition_bp.csv` splits each zero's log-return exactly into
  carry, roll-down and rate change.
- **Realised normal vols** (`curves/realised_vols_bp.csv`): std of h-month changes of
  month-end zero yields, annualised by sqrt(12/h), bp per year, 3m to 10y.
- **Term premium** (`termpremium/{acm,brw}.csv`): Adrian–Crump–Moench (2013), five principal
  components of month-end zeros 1–120 months, VAR(1), excess-return regressions, fitted vs
  expected yields. `brw` replaces the VAR persistence with an iterated bootstrap bias-corrected
  estimate (Bauer–Rudebusch–Wu; Kilian shrinkage keeps it stationary). On short samples
  that correction can overshoot toward a unit root; read the two side by side.
- **TBSP family** (`tbsp/`): monthly portfolios of TBSP.Index (BondSpot, Dec 2006–2019; GPW
  Benchmark PDFs, 2020 on) and the GPWB-B1Y3Y/B1Y4Y/B1Y5Y/B3Y5Y/B5Y sub-indices, a daily
  total-return replica of each from fixing prices, and month-end key-rate durations (triangular
  zero-curve bumps at 1/2/3/5/7/10y that sum to the parallel duration). A fund's estimated
  KRDs read against its benchmark's give its active curve position.
- **Floater margins** (`polgb_curve.floaters`): the discount margin of every WZ (WIBOR 6M) and
  NZ (WIRON) floater on the fixing page, priced off the day's fitted curve with the running
  coupon set at the period start (WZ) or on the day (NZ, in arrears), and `dm_index`, a chained
  level of their mean margin that a bond entering or leaving does not move. A fund's beta to its
  weekly change is its floater spread duration, which a rate factor cannot see.

These follow methods published openly by YieldCartography's author (liquidity-weighted
NSS, ACM/BRW, total-return decomposition); this is an independent implementation on this
package's own curve, not a copy of that site's outputs.

## Cross-check: YieldCartography

`polgb-curve compare` downloads [YieldCartography](https://yieldcartography.com)'s daily Polish
zero curve (1, 2, 5, 10Y, NSS estimates from the public JSON its curves page loads) and writes
`compare/yieldcartography_{daily,summary}.csv`: per tenor, the level gap and how closely the
daily changes agree. The two curves use different bonds, weights and compounding, so levels
differ by design; agreement of daily changes is the test. YieldCartography's data is for
**personal and academic use**: it is never an input to the curve here, and nothing it serves
should be redistributed. `--offline` reuses the cached copy.

## Limits

- The 10Y point is extrapolated on days when the longest eligible bond is under 10 years;
  `max_maturity` says by how much.
- Short bonds have little duration, so a few grosze of price noise are many bp of yield;
  `long_rmse_bp` (bonds over 5 years) is the better fit gauge for the long end.
- First (irregular) coupon periods are not modelled; affected observations are flagged and
  skipped rather than mispriced.

## License

MIT
