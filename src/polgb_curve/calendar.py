"""Polish business-day and Treasury-bond settlement calendar."""
from datetime import date, timedelta
from functools import lru_cache

from dateutil.easter import easter


@lru_cache(None)
def holidays(year: int) -> frozenset:
    """Polish statutory public holidays (Epiphany from 2011, Christmas Eve from 2025)."""
    fixed = [(1, 1), (5, 1), (5, 3), (8, 15), (11, 1), (11, 11), (12, 25), (12, 26)]
    if year >= 2011:
        fixed.append((1, 6))
    if year >= 2025:
        fixed.append((12, 24))
    e = easter(year)
    return frozenset({date(year, m, d) for m, d in fixed} | {e + timedelta(days=n) for n in (0, 1, 49, 60)})


def is_business_day(d: date) -> bool:
    return d.weekday() < 5 and d not in holidays(d.year)


def is_settlement_day(d: date) -> bool:
    """KDPW: Good Friday and 31 December are not settlement days."""
    return is_business_day(d) and d != easter(d.year) - timedelta(days=2) and (d.month, d.day) != (12, 31)


def settlement_date(trade: date, lag: int = 2) -> date:
    """T+lag settlement for a BondSpot trade date."""
    d, n = trade, 0
    while n < lag:
        d += timedelta(days=1)
        n += is_settlement_day(d)
    return d


def following(d: date) -> date:
    """Payment date: following business day."""
    while not is_business_day(d):
        d += timedelta(days=1)
    return d
