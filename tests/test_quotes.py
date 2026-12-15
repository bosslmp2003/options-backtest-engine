import pandas as pd
import pytest

from helpers import CALL_100, EXPIRY, frame, row, ts
from optbt.quotes import Contract, NoQuote, QuoteBook, QuotePolicy, normalize_quotes


def reason(book, contract, clock, **options):
    with pytest.raises(NoQuote) as caught:
        book.quote(contract, ts(clock), **options)
    return caught.value.reason


def test_each_rule_names_its_own_reason():
    data, issues = normalize_quotes(frame(
        row("10:00", 1.00, 1.10, strike=100),            # a good market
        row("10:00", float("nan"), 1.10, strike=101),
        row("10:00", -0.10, 1.10, strike=102),
        row("10:00", 0.00, 0.00, strike=103),
        row("10:00", 1.20, 1.00, strike=104),
        row("10:00", 0.01, 0.03, strike=105),            # mid 0.02, below the 0.05 minimum
        row("10:00", 1.00, 2.00, strike=106),            # spread 1.00 against a limit of 0.75
        row("16:00", 1.00, 1.10, strike=107),            # stamped at the close
        row("11:00", 1.00, 1.10, strike=108, day="2024-03-09"),   # a Saturday
    ))
    by_strike = data.set_index("strike")
    assert by_strike["defect"].to_dict() == {
        100.0: "", 101.0: "nonfinite", 102.0: "negative_bid", 103.0: "nonpositive_ask",
        104.0: "crossed", 105.0: "", 106.0: "", 107.0: "outside_session", 108.0: "outside_session"}
    assert by_strike["screen"].to_dict() == {
        100.0: "", 101.0: "", 102.0: "", 103.0: "", 104.0: "", 105.0: "tiny_mid",
        106.0: "wide_spread", 107.0: "", 108.0: ""}
    assert issues["rows"] == 9 and issues["tradable_rows"] == 1
    assert issues["crossed"] == 1 and issues["outside_session"] == 2


def test_a_value_exactly_on_a_threshold_passes():
    data, _ = normalize_quotes(frame(
        row("10:00", 0.04, 0.06, strike=100),   # mid exactly 0.05
        row("10:00", 0.30, 0.50, strike=101),   # spread 0.20, exactly half of the 0.40 mid
        row("10:00", 0.29, 0.50, strike=102),   # one cent wider
        row("10:00", 0.03, 0.05, strike=103),   # mid one cent under the minimum
    ))
    assert data.set_index("strike")["screen"].to_dict() == {
        100.0: "", 101.0: "", 102.0: "wide_spread", 103.0: "tiny_mid"}


def test_unreadable_rows_are_dropped_and_counted():
    data, issues = normalize_quotes(frame(
        row("10:00", 1.00, 1.10),
        (1709650800, EXPIRY, 100.0, "C", 1.00, 1.10),              # a numeric timestamp is never guessed
        ("2024-03-05 10:00", "soon", 100.0, "C", 1.00, 1.10),
        ("2024-03-05 10:00", EXPIRY, -5.0, "C", 1.00, 1.10),
        ("2024-03-05 10:00", EXPIRY, 100.0, "X", 1.00, 1.10),
        ("2024-03-05 10:01", EXPIRY, 100.0, " call ", True, "1.10"),   # a bool is not a price
        ("2024-03-05 10:02", EXPIRY, "100", "put", "1.00", "1.10"),    # numeric text is
    ))
    assert issues["unreadable_rows"] == 4
    assert list(data["right"]) == ["C", "C", "P"]
    assert list(data["defect"]) == ["", "nonfinite", ""]
    assert data["mid"].iloc[2] == pytest.approx(1.05)


def test_identical_duplicates_merge_and_conflicting_ones_block():
    same = QuoteBook(frame(row("10:00", 1.00, 1.10), row("10:00", 1.00, 1.10)))
    assert same.issues["duplicate_rows"] == 1
    assert same.quote(CALL_100, ts("10:00")).bid == 1.00
    first, second = row("10:00", 1.00, 1.10), row("10:00", 1.02, 1.10)
    for rows in ((first, second), (second, first)):      # row order never picks a price
        assert reason(QuoteBook(frame(*rows)), CALL_100, "10:00") == "conflicting_duplicate"


def test_a_naive_stamp_and_its_utc_form_are_the_same_instant():
    book = QuoteBook(frame(row("10:00", 1.00, 1.10),
                           ("2024-03-05T15:00:00+00:00", EXPIRY, 100.0, "C", 1.00, 1.10)))
    assert len(book.data) == 1 and book.issues["duplicate_rows"] == 1


def test_a_newer_bad_row_blocks_an_older_good_one():
    book = QuoteBook(frame(row("10:00", 1.00, 1.10), row("10:01", 1.20, 1.00)))
    assert book.quote(CALL_100, ts("10:00")).ask == 1.10
    assert reason(book, CALL_100, "10:01") == "crossed"
    assert reason(book, CALL_100, "10:02") == "crossed"
    assert book.chain(ts("10:01")).empty


def test_a_quote_goes_stale_after_the_maximum_age():
    book = QuoteBook(frame(row("10:00", 1.00, 1.10)))        # 120 seconds by default
    assert book.quote(CALL_100, ts("10:02")).timestamp == ts("10:00")
    assert reason(book, CALL_100, "10:02:01") == "no_fresh_quote"
    assert reason(book, CALL_100, "09:59") == "no_fresh_quote"


def test_a_quote_never_crosses_into_the_next_session():
    patient = QuotePolicy(max_age_seconds=1e6)
    book = QuoteBook(frame(row("15:59", 1.00, 1.10, day="2024-03-04"), row("10:00", 1.00, 1.10, strike=105)), patient)
    assert book.quote(CALL_100, ts("15:59", "2024-03-04")).bid == 1.00
    assert reason(book, CALL_100, "09:30") == "no_fresh_quote"


def test_lookups_outside_the_session_and_past_expiry_fail():
    old = Contract.of("2024-03-04", 100, "C")
    book = QuoteBook(frame(row("10:00", 1.00, 1.10), row("10:00", 1.00, 1.10, expiration="2024-03-04")))
    assert reason(book, CALL_100, "16:00") == "outside_session"
    assert reason(book, old, "10:00") == "expired"
    assert reason(book, Contract.of(EXPIRY, 250, "P"), "10:00") == "unknown_contract"
    assert book.chain(ts("16:00")).empty
    assert list(book.chain(ts("10:00"))["expiration"].astype(str)) == [EXPIRY]


def test_entry_screens_do_not_apply_to_a_position_already_held():
    book = QuoteBook(frame(row("10:00", 1.00, 2.00), row("10:00", 0.00, 0.03, strike=105)))
    assert reason(book, CALL_100, "10:00") == "wide_spread"
    assert book.quote(CALL_100, ts("10:00"), opening=False).mid == pytest.approx(1.50)
    assert book.chain(ts("10:00")).empty
    assert len(book.chain(ts("10:00"), opening=False)) == 2


def test_later_rows_cannot_change_an_earlier_answer():
    past = [row("10:00", 1.00, 1.10), row("10:04", 1.02, 1.12), row("10:05", 2.00, 2.10, strike=105)]
    future = [row("10:06", 9.00, 1.00), row("10:06", 5.00, 5.10, strike=105), row("11:00", 0.00, 0.00)]
    before, after = QuoteBook(frame(*past)), QuoteBook(frame(*future, *past))
    pd.testing.assert_frame_equal(before.chain(ts("10:05")), after.chain(ts("10:05")))
    assert before.quote(CALL_100, ts("10:05")) == after.quote(CALL_100, ts("10:05"))
    assert len(after.chain(ts("10:05"))) == 2


def test_a_missing_column_or_a_bad_policy_raises():
    with pytest.raises(ValueError):
        normalize_quotes(frame(row("10:00", 1.00, 1.10)).drop(columns="ask"))
    with pytest.raises(ValueError):
        QuotePolicy(min_mid=-1)
