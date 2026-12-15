"""Hand-checked accounting. Every expected number is worked out in a comment."""
import pytest

from helpers import CALL_100, CALL_105, fill
from optbt.fees import FeeModel
from optbt.ledger import Ledger


def test_placeholder_fee_schedule():
    fees = FeeModel()                      # 0.65 a contract, at least 1.00 a leg
    assert fees.fee(1) == 1.00
    assert fees.fee(2) == 1.30
    assert fees.fee(-3) == 1.95            # a sale costs the same as a purchase
    assert fees.fee(10) == 6.50
    assert fees.fee(0) == 0.0
    with pytest.raises(ValueError):
        FeeModel(per_contract=-0.01)


def test_long_round_trip_by_hand():
    ledger = Ledger()
    ledger.apply(fill(+2, 2.00, 1.30))     # pay 2 x 100 x 2.00 + 1.30 = 401.30
    assert ledger.cash == pytest.approx(-401.30)
    assert ledger.position("t1", CALL_100).basis == pytest.approx(401.30)
    ledger.apply(fill(-2, 2.50, 1.30))     # receive 2 x 100 x 2.50 - 1.30 = 498.70
    ledger.check()
    assert ledger.cash == pytest.approx(97.40)        # 498.70 - 401.30
    assert ledger.realized == pytest.approx(97.40)
    trade = ledger.trades().iloc[0]
    assert trade["flat"] and trade["fills"] == 2
    assert trade["entry_cash"] == pytest.approx(401.30)
    assert trade["fees"] == pytest.approx(2.60)
    assert trade["net_pnl"] == pytest.approx(97.40)
    assert trade["roi_pct"] == pytest.approx(100 * 97.40 / 401.30)   # 24.27%


def test_partial_sale_releases_basis_at_average_cost():
    ledger = Ledger()
    ledger.apply(fill(+1, 2.00, 1.00))     # -201
    ledger.apply(fill(+1, 3.00, 1.00))     # -301, basis 502 for two contracts
    ledger.apply(fill(-1, 4.00, 1.00))     # +399 against half the basis, 251
    ledger.check()
    held = ledger.position("t1", CALL_100)
    assert held.quantity == 1 and held.basis == pytest.approx(251.00)
    assert ledger.realized == pytest.approx(148.00)   # 399 - 251
    assert ledger.cash == pytest.approx(-103.00)      # -201 - 301 + 399 = 148 - 251
    # NAV at 3.50: cash -103 + 350 = 247, which is realized 148 + unrealized (350 - 251) 99.
    assert ledger.nav({CALL_100: 3.50}) == pytest.approx(247.00)
    trade = ledger.trades().iloc[0]
    assert not trade["flat"] and trade["net_pnl"] is None and trade["roi_pct"] is None
    with pytest.raises(KeyError):
        ledger.nav({})                     # an open position with no price has no NAV


def test_short_round_trip_by_hand():
    ledger = Ledger(starting_cash=1000.0)
    ledger.apply(fill(-1, 2.00, 1.00))     # receive 200 - 1 = 199
    assert ledger.position("t1", CALL_100).basis == pytest.approx(-199.00)
    assert ledger.nav({CALL_100: 2.00}) == pytest.approx(999.00)   # down the fee only
    ledger.apply(fill(+1, 1.50, 1.00))     # pay 150 + 1 = 151
    ledger.check()
    assert ledger.realized == pytest.approx(48.00)    # 199 - 151
    assert ledger.cash == pytest.approx(1048.00)
    assert ledger.trades().iloc[0]["roi_pct"] is None   # opened for a credit: no return defined


def test_two_trades_on_the_same_contract_stay_separate():
    ledger = Ledger()
    ledger.apply(fill(+1, 2.00, 1.00, trade_id="a"))
    ledger.apply(fill(+1, 2.20, 1.00, trade_id="b"))
    ledger.apply(fill(-1, 2.10, 1.00, trade_id="a"))
    ledger.check()
    trades = ledger.trades().set_index("trade_id")
    assert trades.loc["a", "net_pnl"] == pytest.approx(8.00)     # 209 - 201
    assert not trades.loc["b", "flat"]
    assert list(ledger.open_positions()) == [("b", CALL_100)]


def test_a_fill_may_not_reverse_a_position_or_carry_a_negative_fee():
    ledger = Ledger()
    ledger.apply(fill(+1, 2.00, 1.00))
    with pytest.raises(ValueError):
        ledger.apply(fill(-2, 2.00, 1.00))
    with pytest.raises(ValueError):
        ledger.apply(fill(+1, 2.00, -1.00))
    with pytest.raises(ValueError):
        ledger.apply(fill(0, 2.00, 0.00, contract=CALL_105))
    ledger.check()
    assert ledger.cash == pytest.approx(-201.00) and len(ledger.rows) == 1


def test_check_catches_cash_that_does_not_reconcile():
    ledger = Ledger()
    ledger.apply(fill(+1, 2.00, 1.00))
    ledger.cash += 5.0
    with pytest.raises(AssertionError):
        ledger.check()
