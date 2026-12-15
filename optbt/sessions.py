"""US equity-option regular sessions, 2019 through 2026, in New York time.

Single-stock options trade 09:30 to 16:00, or to 13:00 on the half days. This
module knows sessions only, not trading halts. A date outside the supported
years raises, so a backtest never runs on a guessed schedule.

The holidays and early closes follow the schedules published by NYSE Group,
including the one-off closure of 2025-01-09.
"""
from datetime import date, datetime, timedelta
from functools import lru_cache

import pandas as pd
from dateutil.easter import easter

NY = "America/New_York"
FIRST_YEAR, LAST_YEAR = 2019, 2026


def as_date(value) -> date:
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("Missing date")
        return value.tz_convert(NY).date() if value.tzinfo else value.date()
    if isinstance(value, datetime):
        return as_date(pd.Timestamp(value))
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise TypeError("Date must be an ISO date or a date/datetime object")


def ny_timestamp(value) -> pd.Timestamp:
    """A naive stamp means New York local time. Numeric epochs are refused."""
    if not isinstance(value, (str, date, datetime, pd.Timestamp)):
        raise TypeError("Timestamp must be ISO text or a date/datetime object")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("Missing timestamp")
    return stamp.tz_localize(NY) if stamp.tzinfo is None else stamp.tz_convert(NY)


def _nth_weekday(year, month, weekday, n):
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _observed(day):
    return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))


@lru_cache(maxsize=None)
def _holidays(year):
    new_year = date(year, 1, 1)
    holidays = {
        _nth_weekday(year, 1, 0, 3), _nth_weekday(year, 2, 0, 3),
        easter(year) - timedelta(days=2),
        date(year, 5, 31) - timedelta(days=date(year, 5, 31).weekday()),
        _observed(date(year, 7, 4)), _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4), _observed(date(year, 12, 25)),
    }
    # A New Year's Day that falls on a Saturday is not observed on the Friday.
    if new_year.weekday() != 5:
        holidays.add(_observed(new_year))
    if year >= 2022:
        holidays.add(_observed(date(year, 6, 19)))
    if year == 2025:
        holidays.add(date(2025, 1, 9))
    return frozenset(holidays)


@lru_cache(maxsize=4096)
def session_open_close(day) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """(open, close) of a session day, or None when the market is closed."""
    day = as_date(day)
    if not FIRST_YEAR <= day.year <= LAST_YEAR:
        raise ValueError(f"Sessions are known for {FIRST_YEAR}-{LAST_YEAR} only, got {day}")
    if day.weekday() >= 5 or day in _holidays(day.year):
        return None
    early = (day == _nth_weekday(day.year, 11, 3, 4) + timedelta(days=1)
             or (day.month, day.day) == (12, 24)
             or ((day.month, day.day) == (7, 3) and day.weekday() <= 3))
    return (ny_timestamp(f"{day} 09:30"),
            ny_timestamp(f"{day} {'13:00' if early else '16:00'}"))


def in_session(when) -> bool:
    """True from the open up to, but not including, the closing instant.

    A quote stamped at the close describes a market that can no longer be
    traded, so the engine never decides, fills or marks on it.
    """
    stamp = ny_timestamp(when)
    session = session_open_close(stamp.date())
    return session is not None and session[0] <= stamp < session[1]


def previous_session(day) -> date:
    day = as_date(day) - timedelta(days=1)
    while session_open_close(day) is None:
        day -= timedelta(days=1)
    return day


def next_session(day) -> date:
    day = as_date(day) + timedelta(days=1)
    while session_open_close(day) is None:
        day += timedelta(days=1)
    return day


def add_sessions(day, count: int) -> date:
    """The session `count` sessions after `day` (before it when negative)."""
    day = as_date(day)
    if session_open_close(day) is None:
        raise ValueError(f"Not a trading session: {day}")
    step = next_session if count >= 0 else previous_session
    for _ in range(abs(int(count))):
        day = step(day)
    return day


def session_days(first, count: int) -> list[date]:
    """`count` consecutive sessions, starting at `first` or the next open day."""
    day = as_date(first)
    if session_open_close(day) is None:
        day = next_session(day)
    days = [day]
    while len(days) < count:
        days.append(next_session(days[-1]))
    return days
