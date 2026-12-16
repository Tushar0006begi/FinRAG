"""Old vs new income-tax regime comparison (resident individual below 60, salaried, FY 2025-26).

Simplified for demonstration: no surcharge, HRA/home-loan optional inputs, standard deduction applied.
Verify against incometax.gov.in before relying on it."""
from __future__ import annotations

from dataclasses import dataclass

NEW_SLABS = [(400_000, 0.0), (800_000, 0.05), (1_200_000, 0.10), (1_600_000, 0.15),
             (2_000_000, 0.20), (2_400_000, 0.25), (float("inf"), 0.30)]
OLD_SLABS = [(250_000, 0.0), (500_000, 0.05), (1_000_000, 0.20), (float("inf"), 0.30)]
NEW_STD, OLD_STD, CESS = 75_000, 50_000, 0.04
NEW_REBATE_LIMIT, OLD_REBATE_LIMIT = 1_200_000, 500_000
LIMITS = {"80C": 150_000, "80CCD(1B)": 50_000, "80D": 25_000}


def slab_tax(taxable: float, slabs) -> float:
    tax, lower = 0.0, 0.0
    for upper, rate in slabs:
        if taxable > lower:
            tax += (min(taxable, upper) - lower) * rate
        lower = upper
    return tax


def new_regime_tax(gross: float) -> dict:
    taxable = max(gross - NEW_STD, 0.0)
    tax = slab_tax(taxable, NEW_SLABS)
    if taxable <= NEW_REBATE_LIMIT:
        tax = 0.0
    else:                                   # marginal relief: tax can't exceed income above the limit
        tax = min(tax, taxable - NEW_REBATE_LIMIT)
    return {"taxable": taxable, "tax": tax * (1 + CESS)}


def old_regime_tax(gross: float, d80c=0.0, d80ccd1b=0.0, d80d=0.0, other=0.0) -> dict:
    deductions = (min(d80c, LIMITS["80C"]) + min(d80ccd1b, LIMITS["80CCD(1B)"])
                  + min(d80d, LIMITS["80D"]) + other)
    taxable = max(gross - OLD_STD - deductions, 0.0)
    tax = 0.0 if taxable <= OLD_REBATE_LIMIT else slab_tax(taxable, OLD_SLABS)
    return {"taxable": taxable, "tax": tax * (1 + CESS), "deductions": deductions}


@dataclass
class RegimeComparison:
    gross: float
    new: dict
    old: dict

    @property
    def better(self) -> str:
        return "new" if self.new["tax"] <= self.old["tax"] else "old"

    @property
    def saving(self) -> float:
        return abs(self.new["tax"] - self.old["tax"])


def compare_regimes(gross: float, d80c=0.0, d80ccd1b=0.0, d80d=0.0, other=0.0) -> RegimeComparison:
    return RegimeComparison(gross, new_regime_tax(gross), old_regime_tax(gross, d80c, d80ccd1b, d80d, other))
