from datetime import date

import pandas as pd
import pytest

from optbt.sessions import (add_sessions, in_session, ny_timestamp, previous_session,
                            session_days, session_open_close)


@pytest.mark.parametrize("day", [
    "2024-07-04",   # Independence Day
    "2024-03-29",   # Good Friday
    "2022-06-20",   # Juneteenth, observed on the Monday
    "2020-07-03",   # July 4 on a Saturday, observed on the Friday
    "2025-01-09",   # one-off closure
    "2024-03-09",   # Saturday
])
def test_closed_days(day):
    assert session_open_close(day) is None


@pytest.mark.parametrize("day", [
    "2021-06-18",   # Juneteenth was not a market holiday before 2022
    "2021-12-31",   # New Year's Day on a Saturday is not observed on the Friday
    "2019-12-31",
])
def test_open_days(day):
    assert session_open_close(day) is not None


@pytest.mark.parametrize("day", ["2024-11-29", "2024-12-24", "2024-07-03", "2019-07-03"])
def test_half_days_close_at_one(day):
    opened, close = session_open_close(day)
    assert (opened.hour, opened.minute) == (9, 30)
    assert (close.hour, close.minute) == (13, 0)


def test_the_open_follows_daylight_saving_time():
    before, after = session_open_close("2024-03-08")[0], session_open_close("2024-03-11")[0]
    assert before.tz_convert("UTC").hour == 14
    assert after.tz_convert("UTC").hour == 13


@pytest.mark.parametrize("day", ["2018-12-31", "2027-01-04"])
def test_a_date_outside_the_known_years_raises(day):
    with pytest.raises(ValueError):
        session_open_close(day)


def test_the_closing_instant_is_not_in_session():
    assert in_session("2024-03-05 09:30")
    assert in_session("2024-03-05 15:59")
    assert not in_session("2024-03-05 16:00")
    assert not in_session("2024-03-05 09:29")
    assert in_session("2024-11-29 12:59")
    assert not in_session("2024-11-29 13:00")
    assert not in_session("2024-03-09 11:00")


def test_a_naive_stamp_is_new_york_time_and_a_number_is_refused():
    assert ny_timestamp("2024-03-05 10:00") == pd.Timestamp("2024-03-05 15:00", tz="UTC")
    assert ny_timestamp("2024-03-05T15:00:00+00:00").hour == 10
    with pytest.raises(TypeError):
        ny_timestamp(1709650800)


def test_counting_sessions_steps_over_closed_days():
    assert add_sessions("2024-03-28", 1) == date(2024, 4, 1)      # over Good Friday and a weekend
    assert add_sessions("2024-04-01", -1) == date(2024, 3, 28)
    assert previous_session("2024-04-01") == date(2024, 3, 28)
    assert session_days("2024-03-29", 2) == [date(2024, 4, 1), date(2024, 4, 2)]
    with pytest.raises(ValueError):
        add_sessions("2024-03-29", 1)
