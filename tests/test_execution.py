"""Fills at the NBBO, with the numbers worked out by hand."""
import pytest

from helpers import CALL_100, CALL_105, fill, frame, row, ts
from optbt.execution import Leg, Order, Rejection, execute, fill_price
from optbt.fees import FeeModel
from optbt.ledger import Ledger
from optbt.quotes import QuoteBook

FEES = FeeModel()


def test_the_fill_line_moves_the_price_from_the_mid_to_the_far_side():
    assert fill_price(2.00, 2.20, True, 1.0) == 2.20     # buy at the ask
    assert fill_price(2.00, 2.20, False, 1.0) == 2.00    # sell at the bid
    assert fill_price(2.00, 2.20, True, 0.5) == 2.15
    assert fill_price(2.00, 2.20, False, 0.5) == 2.05
    assert fill_price(2.00, 2.20, True, 0.0) == fill_price(2.00, 2.20, False, 0.0) == 2.10
    with pytest.raises(ValueError):
        fill_price(2.00, 2.20, True, 1.5)


def test_a_single_leg_buys_at_the_ask_and_records_the_quote_it_used():
    book = QuoteBook(frame(row("10:00", 2.00, 2.20)))
    (bought,) = execute(Order.buy("t1", CALL_100), book, ts("10:01"), Ledger(), FEES)
    assert (bought.price, bought.fee, bought.quantity) == (2.20, 1.00, 1)
    assert bought.cashflow == pytest.approx(-221.00)     # 100 x 2.20 + 1.00
    assert bought.timestamp == ts("10:01") and bought.quote_time == ts("10:00")


def test_a_debit_spread_round_trip_by_hand():
    book = QuoteBook(frame(
        row("10:00", 3.00, 3.10, strike=100), row("10:00", 1.20, 1.30, strike=105),
        row("11:00", 4.00, 4.10, strike=100), row("11:00", 1.80, 1.90, strike=105)))
    ledger = Ledger()
    opening = Order("spread", (Leg(CALL_100, +1), Leg(CALL_105, -1)))
    closing = Order("spread", (Leg(CALL_100, -1), Leg(CALL_105, +1)))
    for one in execute(opening, book, ts("10:00"), ledger, FEES):
        ledger.apply(one)
    # Buy the 100 call at 3.10: -311. Sell the 105 call at 1.20: +119. Net debit 192.
    assert ledger.cash == pytest.approx(-192.00)
    for one in execute(closing, book, ts("11:00"), ledger, FEES):
        ledger.apply(one)
    # Sell the 100 call at 4.00: +399. Buy back the 105 call at 1.90: -191. Net credit 208.
    ledger.check()
    trade = ledger.trades().iloc[0]
    assert trade["entry_cash"] == pytest.approx(192.00)
    assert trade["fees"] == pytest.approx(4.00)
    assert trade["net_pnl"] == pytest.approx(16.00)
    assert trade["roi_pct"] == pytest.approx(100 * 16 / 192)       # 8.33%


def test_an_order_is_filled_whole_or_not_at_all():
    book = QuoteBook(frame(row("10:00", 3.00, 3.10, strike=100), row("10:00", 1.30, 1.20, strike=105)))
    ledger = Ledger()
    order = Order("spread", (Leg(CALL_100, +1), Leg(CALL_105, -1)))
    outcome = execute(order, book, ts("10:00"), ledger, FEES)
    assert isinstance(outcome, Rejection)
    assert (outcome.reason, outcome.contract) == ("crossed", CALL_105)
    assert ledger.rows == [] and ledger.cash == 0.0


@pytest.mark.parametrize("clock, expected", [("10:00", "wide_spread"), ("10:03", "no_fresh_quote"),
                                             ("16:00", "outside_session")])
def test_a_rejection_says_why(clock, expected):
    book = QuoteBook(frame(row("10:00", 1.00, 2.00)))
    outcome = execute(Order.buy("t1", CALL_100), book, ts(clock), Ledger(), FEES)
    assert outcome.reason == expected


def test_a_held_position_can_be_sold_on_a_quote_too_wide_to_buy():
    book = QuoteBook(frame(row("10:00", 1.00, 2.00)))
    ledger = Ledger()
    ledger.apply(fill(+1, 1.50, 1.00))
    (sold,) = execute(Order.sell("t1", CALL_100), book, ts("10:00"), ledger, FEES)
    assert sold.price == 1.00 and sold.quantity == -1
    oversized = execute(Order.sell("t1", CALL_100, quantity=2), book, ts("10:00"), ledger, FEES)
    assert oversized.reason == "exceeds_position"


def test_a_zero_bid_cannot_be_shorted_but_a_long_can_be_abandoned_against_it():
    book = QuoteBook(frame(row("10:00", 0.00, 0.04)))
    assert execute(Order.sell("t1", CALL_100), book, ts("10:00"), Ledger(), FEES).reason == "tiny_mid"
    patient = QuoteBook(frame(row("10:00", 0.00, 0.04)), policy=None)
    ledger = Ledger()
    ledger.apply(fill(+1, 1.50, 1.00))                   # paid 151
    (walked,) = execute(Order.sell("t1", CALL_100), patient, ts("10:00"), ledger, FEES)
    assert (walked.price, walked.fee) == (0.0, 0.0)      # nothing received, nothing charged
    ledger.apply(walked)
    ledger.check()
    assert ledger.trades().iloc[0]["net_pnl"] == pytest.approx(-151.00)
    halfway = Ledger()
    halfway.apply(fill(+1, 1.50, 1.00))
    (sold,) = execute(Order.sell("t1", CALL_100), patient, ts("10:00"), halfway, FEES, fill_line=0.5)
    assert (sold.price, sold.fee) == (0.01, 1.00)        # mid 0.02, halfway to the zero bid


def test_a_short_cannot_be_opened_on_a_zero_bid_even_when_the_screens_allow_it():
    from optbt.quotes import QuotePolicy
    loose = QuoteBook(frame(row("10:00", 0.00, 0.20)), QuotePolicy(min_mid=0.0, max_spread_ratio=2.0))
    assert execute(Order.sell("t1", CALL_100), loose, ts("10:00"), Ledger(), FEES).reason == "zero_bid"


def test_an_order_must_be_well_formed():
    with pytest.raises(ValueError):
        Order("t1", ())
    with pytest.raises(ValueError):
        Order.buy("t1", CALL_100, quantity=0)
    with pytest.raises(ValueError):
        Order("t1", (Leg(CALL_100, 1), Leg(CALL_100, -1)))
