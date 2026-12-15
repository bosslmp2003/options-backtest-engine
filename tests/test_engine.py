"""The event loop on a few handwritten quotes."""
import math

import pytest

from helpers import CALL_100, CALL_105, Script, frame, row, ts
from optbt.engine import EngineConfig, Skip, run
from optbt.execution import Order
from optbt.quotes import QuoteBook
from optbt.report import summarise

QUOTES = frame(
    row("10:00", 2.00, 2.20), row("10:01", 2.10, 2.30), row("10:02", 2.40, 2.60),
    row("10:03", 2.55, 2.75), row("15:40", 2.50, 2.70))
BUY_THEN_SELL = {"10:00": [Order.buy("t1", CALL_100)], "10:02": [Order.sell("t1", CALL_100)]}


def test_an_order_fills_one_bar_after_the_decision_by_default():
    result = run(QuoteBook(QUOTES), Script(BUY_THEN_SELL))
    assert list(result.fills["timestamp"]) == [ts("10:01"), ts("10:03")]
    assert list(result.fills["price"]) == [2.30, 2.55]
    trade = result.trades.iloc[0]
    # Buy at 2.30: -231. Sell at 2.55: +254. Net 23.
    assert trade["status"] == "completed" and trade["net_pnl"] == pytest.approx(23.00)
    assert trade["roi_pct"] == pytest.approx(100 * 23 / 231)


def test_with_no_latency_an_order_fills_on_the_bar_that_decided_it():
    result = run(QuoteBook(QUOTES), Script(BUY_THEN_SELL), EngineConfig(latency_bars=0))
    assert list(result.fills["timestamp"]) == [ts("10:00"), ts("10:02")]
    # Buy at 2.20: -221. Sell at 2.40: +239. Net 18.
    assert result.trades.iloc[0]["net_pnl"] == pytest.approx(18.00)


def test_nav_at_the_end_of_the_session_by_hand():
    held = {"10:00": [Order.buy("t1", CALL_100)]}
    result = run(QuoteBook(QUOTES), Script(held), EngineConfig(starting_cash=1000.0))
    mark = result.nav.iloc[-1]
    assert mark["timestamp"] == ts("15:40") and mark["open_positions"] == 1
    assert mark["cash"] == pytest.approx(769.00)               # 1000 - 231
    assert mark["nav_mid"] == pytest.approx(1029.00)           # 769 + 100 x 2.60
    assert mark["nav_liquidation"] == pytest.approx(1018.00)   # 769 + 100 x 2.50 - 1.00
    trade = result.trades.iloc[0]
    assert trade["status"] == "incomplete" and trade["reason"] == "open_at_end_of_data"


def test_a_trade_that_cannot_be_closed_is_incomplete_and_never_valued_at_zero():
    quotes = frame(row("10:00", 2.00, 2.20), row("10:01", 2.10, 2.30),
                   *(row(f"10:{minute:02d}", 1.00, 1.10, strike=105) for minute in range(2, 10)))
    plan = {"10:00": [Order.buy("t1", CALL_100)], "10:05": [Order.sell("t1", CALL_100)]}
    result = run(QuoteBook(quotes), Script(plan))
    trade = result.trades.iloc[0]
    assert (trade["status"], trade["reason"]) == ("incomplete", "no_fresh_quote")
    assert math.isnan(trade["net_pnl"]) and math.isnan(trade["roi_pct"])
    assert trade["entry_cash"] == pytest.approx(231.00)
    mark = result.nav.iloc[-1]
    assert mark["unmarked"] == 1 and math.isnan(mark["nav_mid"]) and math.isnan(mark["nav_liquidation"])
    summary = summarise(result.trades)
    assert (summary["completed"], summary["incomplete"], summary["coverage_pct"]) == (0, 1, 0.0)
    assert summary["incomplete_entry_cash"] == pytest.approx(231.00)
    assert math.isnan(summary["roi_mean_pct"])


def test_skipped_and_rejected_trades_are_reported_with_their_reason():
    quotes = frame(row("10:00", 2.00, 2.20), row("10:01", 2.30, 2.10), row("10:02", 2.00, 2.20))
    plan = {"10:00": [Order.buy("bad-entry", CALL_100), Skip("nothing-to-do", "no_candidate")],
            "10:02": [Order.buy("too-late", CALL_100), Order.buy("unknown", CALL_105)]}
    result = run(QuoteBook(quotes), Script(plan))
    status = result.trades.set_index("trade_id")[["status", "reason"]].to_dict("index")
    assert status == {
        "bad-entry": {"status": "rejected", "reason": "crossed"},
        "nothing-to-do": {"status": "skipped", "reason": "no_candidate"},
        "too-late": {"status": "rejected", "reason": "no_bar_left"},
        "unknown": {"status": "rejected", "reason": "no_bar_left"},
    }
    assert result.fills.empty and result.ledger.cash == 0.0
    assert list(result.rejections["reason"]) == ["crossed", "no_bar_left", "no_bar_left"]
    summary = summarise(result.trades)
    assert (summary["attempted"], summary["rejected"], summary["skipped"]) == (4, 3, 1)


def test_the_strategy_sees_pending_orders_and_its_own_position():
    seen = []

    class Watcher:
        def on_bar(self, view, ledger, pending):
            seen.append((view.when, sorted(pending), ledger.position("t1", CALL_100).quantity))
            return [Order.buy("t1", CALL_100)] if view.when == ts("10:00") else []

    run(QuoteBook(QUOTES), Watcher(), EngineConfig(latency_bars=2))
    assert seen[:4] == [(ts("10:00"), [], 0), (ts("10:01"), ["t1"], 0),
                        (ts("10:02"), [], 1), (ts("10:03"), [], 1)]


def test_bad_engine_settings_raise():
    with pytest.raises(ValueError):
        EngineConfig(fill_line=1.2)
    with pytest.raises(ValueError):
        EngineConfig(latency_bars=-1)
