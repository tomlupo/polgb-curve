from datetime import date

from polgb_curve.calendar import following, is_business_day, settlement_date


def test_epiphany_holiday_from_2011():
    assert is_business_day(date(2010, 1, 6))
    assert not is_business_day(date(2011, 1, 6))


def test_christmas_eve_from_2025():
    assert is_business_day(date(2024, 12, 24))
    assert not is_business_day(date(2025, 12, 24))


def test_settlement_skips_weekend_and_31_dec():
    assert settlement_date(date(2026, 12, 11)) == date(2026, 12, 15)  # Fri -> Tue
    assert settlement_date(date(2026, 12, 29)) == date(2027, 1, 4)  # 31 Dec, 1 Jan, weekend skipped


def test_following():
    assert following(date(2026, 4, 25)) == date(2026, 4, 27)  # Saturday -> Monday
