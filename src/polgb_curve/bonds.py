"""Cash-flow conventions of Polish Treasury bonds: the one place that knows them.

Series names, coupon dates, payment dates, accrued interest, curve time and the BondSpot yield
formula. The curve fit, the reference inference, the TBSP replica and the floater margins all ask
this module, so a convention changes once.
"""
from datetime import date
from functools import lru_cache

import numpy as np

from .calendar import following

NOMINAL = r'(OK|PS|DS|WS)\d{4}'  # zero-coupon and fixed-coupon; floaters/linkers excluded
FLOATER = r'(WZ|NZ)\d{4}'  # WIBOR 6M and WIRON floaters
YEAR = 365  # curve time is ACT/365F


def series_maturity(series: str, day: int = 25) -> date:
    """Maturity a series name implies (PS0731 -> 25 July 2031): the month and year are the name's."""
    return date(2000 + int(series[4:6]), int(series[2:4]), day)


def years(start: date, end: date) -> float:
    return (end - start).days / YEAR


def _back(d: date, months: int) -> date:
    m = d.month - 1 - months
    y, m = d.year + m // 12, m % 12 + 1
    try:
        return date(y, m, d.day)
    except ValueError:
        return date(y, m, 28)


def schedule(maturity: date, settle: date, months: int = 12) -> tuple[date, list[date]]:
    """(previous coupon date, unadjusted coupon dates after ``settle``), every ``months`` back from maturity."""
    prev, dates = _schedule(maturity, settle, months)
    return prev, list(dates)


@lru_cache(maxsize=65536)
def _schedule(maturity: date, settle: date, months: int) -> tuple[date, tuple[date, ...]]:
    dates, k = [], 0
    while (d := _back(maturity, k * months)) > settle:
        dates.append(d)
        k += 1
    return d, tuple(dates[::-1])


def regular_accrued(coupon: float, maturity: date, settle: date) -> float:
    """Accrued interest per 100 on the regular annual schedule, ACT/ACT."""
    if not coupon:
        return 0.0
    prev, dates = schedule(maturity, settle)
    return coupon * (settle - prev).days / (dates[0] - prev).days


def cashflows(coupon: float, maturity: date, settle: date, ex_coupon: bool = False):
    """(payment dates, times in curve years, amounts per 100). ``ex_coupon`` drops the next coupon."""
    dates = schedule(maturity, settle)[1][1 if ex_coupon else 0:]
    pay = [following(d) for d in dates]
    amounts = np.full(len(pay), float(coupon))
    amounts[-1] += 100
    return pay, np.array([years(settle, d) for d in pay]), amounts


def yield_value(amounts: np.ndarray, days: np.ndarray, maturity: date, ytm: float) -> float:
    """Value of the flows at a BondSpot yield: annual compounding, ACT/365 exponents, and simple
    yield once only the final payment is left."""
    if len(days) == 1:
        basis = 366 if maturity.year % 4 == 0 else 365
        return float(amounts[0] / (1 + ytm * days[0] / basis))
    return float(np.sum(amounts * (1 + ytm) ** (-days / YEAR)))


def price_from_ytm(coupon: float, maturity: date, settle: date, ytm: float) -> float:
    """Dirty price per 100 from a BondSpot fixing yield (unadjusted coupon dates, as BondSpot does)."""
    dates = schedule(maturity, settle)[1]
    amounts = np.full(len(dates), float(coupon))
    amounts[-1] += 100
    return yield_value(amounts, np.array([(d - settle).days for d in dates]), maturity, ytm)
