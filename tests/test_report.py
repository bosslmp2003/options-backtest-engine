import math

import pandas as pd
import pytest

from optbt.report import clean_json, summarise, table, validate


def trades(*rows):
    return pd.DataFrame(list(rows), columns=["trade_id", "status", "entry_cash", "net_pnl", "roi_pct"])


GOOD = trades(("a", "completed", 200.0, 50.0, 25.0), ("b", "completed", 400.0, -100.0, -25.0),
              ("c", "completed", 400.0, 20.0, 5.0), ("d", "incomplete", 300.0, None, None),
              ("e", "rejected", None, None, None))


def test_summary_by_hand():
    summary = summarise(GOOD)
    assert (summary["attempted"], summary["completed"], summary["incomplete"], summary["rejected"]) == (5, 3, 1, 1)
    assert summary["coverage_pct"] == pytest.approx(60.0)
    assert summary["pnl_total"] == pytest.approx(-30.0)
    assert summary["pnl_mean"] == pytest.approx(-10.0)
    assert summary["roi_mean_pct"] == pytest.approx(5 / 3)          # (25 - 25 + 5) / 3
    assert summary["roi_median_pct"] == pytest.approx(5.0)
    assert (summary["roi_min_pct"], summary["roi_max_pct"]) == (-25.0, 25.0)
    assert summary["win_pct"] == pytest.approx(200 / 3)
    assert summary["capital_weighted_roi_pct"] == pytest.approx(-3.0)   # -30 on 1000
    assert summary["incomplete_entry_cash"] == pytest.approx(300.0)
    # Standard error of the mean P&L: sample std of (50, -100, 20) over root 3.
    assert summary["pnl_stderr"] == pytest.approx(pd.Series([50.0, -100.0, 20.0]).std() / math.sqrt(3))


def test_the_table_shows_coverage_and_marks_missing_values():
    empty = summarise(trades(("a", "skipped", None, None, None)))
    text = table({"some": summarise(GOOD), "none": empty})
    lines = text.splitlines()
    assert lines[0].split() == ["some", "none"]
    assert lines[1].split() == ["attempted", "5", "1"]
    assert "n/a" in text and "60.0" in text


@pytest.mark.parametrize("bad", [
    trades(("a", "completed", 200.0, 50.0, 30.0)),                      # return does not match
    trades(("a", "completed", 200.0, 50.0, 25.0), ("a", "skipped", None, None, None)),
    trades(("a", "incomplete", 200.0, 10.0, None)),                     # P&L on an open trade
    trades(("a", "done", 200.0, 50.0, 25.0)),
    trades(("a", "completed", 200.0, None, None)),
])
def test_an_inconsistent_trade_table_is_refused(bad):
    with pytest.raises(ValueError):
        validate(bad)


def test_json_output_has_no_nan():
    assert clean_json({"a": float("nan"), "b": pd.Timestamp("2024-03-05"), "c": [1, 2.5]}) == {
        "a": None, "b": "2024-03-05T00:00:00", "c": [1, 2.5]}
