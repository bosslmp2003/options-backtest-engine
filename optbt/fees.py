"""Transaction fees. The numbers are placeholders, not anyone's real schedule."""
from dataclasses import dataclass


@dataclass(frozen=True)
class FeeModel:
    """A per-contract fee with a minimum per order leg, in dollars."""
    per_contract: float = 0.65
    minimum_per_order: float = 1.00

    def __post_init__(self):
        if self.per_contract < 0 or self.minimum_per_order < 0:
            raise ValueError("Fees must be nonnegative")

    def fee(self, contracts: int) -> float:
        contracts = abs(int(contracts))
        if contracts == 0:
            return 0.0
        return round(max(self.per_contract * contracts, self.minimum_per_order), 2)
