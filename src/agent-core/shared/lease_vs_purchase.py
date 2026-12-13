# ---------------------------------------------------------------------------- #
# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0
# ---------------------------------------------------------------------------- #
"""Lease vs. purchase calculator: a port of the Hughes Marino worksheet.

Models slip on this many chained steps, so the agent supplies inputs and this
tool returns exact figures. Defaults are the worksheet's own; results match the
workbook's cached values (see tests/test_lease_vs_purchase.py).
"""

import json

from strands import tool

# Utilities $0.20 + janitorial $0.05 + operating expenses $0.25 per SF per month.
RUNNING_COSTS_PER_SF = 0.50


def _payment(rate: float, n: int, principal: float) -> float:
    return principal * rate / (1 - (1 + rate) ** -n)


def _balance(rate: float, n: int, payment: float, k: int) -> float:
    """Remaining loan balance after k payments."""
    return payment * (1 - (1 + rate) ** -(n - k)) / rate


def compare(
    square_feet: float,
    rent_per_sf_month: float,
    price_per_sf: float,
    triple_net: bool = False,
    tenant_build_out_cost: float = 0,
    purchase_improvements: float = 0,
    annual_rent_increase: float = 0.03,
    down_payment: float = 0.20,
    interest_rate: float = 0.05,
    loan_years: int = 25,
    tax_bracket: float = 0.45,
    property_tax_rate: float = 0.011,
) -> dict:
    """Return the worksheet's 10-year average after-tax monthly cost of each option."""
    # Inputs come from the model; reject ones that would divide by zero with a
    # message it can act on (Strands returns tool exceptions to the model).
    if min(square_feet, interest_rate, loan_years) <= 0:
        raise ValueError("square_feet, interest_rate and loan_years must be positive")
    sf = square_feet
    # Lease. Triple net rent excludes building costs, so add the worksheet's
    # running costs to compare like with like; full service rent includes them.
    monthly_rent = (
        rent_per_sf_month + (RUNNING_COSTS_PER_SF if triple_net else 0)
    ) * sf
    ten_year_total = (
        monthly_rent  # security deposit: one month's rent
        + tenant_build_out_cost
        + sum(monthly_rent * 12 * (1 + annual_rent_increase) ** y for y in range(10))
    )
    lease_avg = ten_year_total / 120
    lease_benefit = monthly_rent * tax_bracket  # year-1 rent, as the worksheet does
    lease_after = lease_avg - lease_benefit

    # Purchase.
    total = price_per_sf * sf + purchase_improvements
    loan = total * (1 - down_payment)
    rate, n = interest_rate / 12, loan_years * 12
    mortgage = _payment(rate, n, loan)
    running = property_tax_rate * total / 12 + RUNNING_COSTS_PER_SF * sf
    depreciation = total * 0.70 / 39 / 12  # land is 30% and doesn't depreciate
    # Average over 10 years; a loan shorter than that is paid off part-way, so
    # only its own payments count (identical to the worksheet when n >= 120).
    paid = min(n, 120)
    interest = (mortgage * paid - (loan - _balance(rate, n, mortgage, paid))) / 120
    avg_mortgage = mortgage * paid / 120
    buy_benefit = tax_bracket * (depreciation + interest + running)
    buy_after = avg_mortgage + running - buy_benefit

    r = round
    return {
        "lease": {
            "monthly_rent": r(monthly_rent),
            "ten_year_total": r(ten_year_total),
            "average_monthly_payment": r(lease_avg),
            "monthly_tax_benefit": r(lease_benefit),
            "after_tax_monthly_cost": r(lease_after),
            "after_tax_cost_per_sf": r(lease_after / sf, 2),
            "upfront_cash": r(monthly_rent + tenant_build_out_cost),
        },
        "purchase": {
            "total_price": r(total),
            "loan": r(loan),
            "upfront_cash": r(down_payment * total + 0.013 * loan),
            "monthly_mortgage": r(mortgage),
            "monthly_property_tax": r(property_tax_rate * total / 12),
            "monthly_running_costs": r(RUNNING_COSTS_PER_SF * sf),
            "total_monthly_payment": r(mortgage + running),
            "monthly_tax_benefit": r(buy_benefit),
            "tax_benefit_parts": {
                "depreciation": r(tax_bracket * depreciation),
                "interest": r(tax_bracket * interest),
                "running_costs": r(tax_bracket * running),
            },
            "after_tax_monthly_cost": r(buy_after),
            "after_tax_cost_per_sf": r(buy_after / sf, 2),
        },
        "monthly_difference_lease_minus_buy": r(lease_after - buy_after),
        "assumptions": {
            "annual_rent_increase": annual_rent_increase,
            "security_deposit": "1 month of rent",
            "rent_type": (
                "triple net (+$0.50/SF/month running costs added)"
                if triple_net
                else "full service"
            ),
            "down_payment": down_payment,
            "closing_costs": "1.3% of the loan",
            "interest_rate": interest_rate,
            "loan_years": loan_years,
            "land_share": 0.30,
            "depreciation_years": 39,
            "tax_bracket": tax_bracket,
            "property_tax_rate": property_tax_rate,
            "running_costs_per_sf_month": RUNNING_COSTS_PER_SF,
            "period": "10-year average; excludes equity build-up, appreciation, "
            "and what the down payment could earn elsewhere",
        },
    }


@tool
def lease_vs_purchase(
    square_feet: float,
    rent_per_sf_month: float,
    price_per_sf: float,
    triple_net: bool = False,
    tenant_build_out_cost: float = 0,
    purchase_improvements: float = 0,
    annual_rent_increase: float = 0.03,
    down_payment: float = 0.20,
    interest_rate: float = 0.05,
    loan_years: int = 25,
    tax_bracket: float = 0.45,
    property_tax_rate: float = 0.011,
) -> str:
    """Compare leasing vs. buying with the Hughes Marino Lease vs. Purchase Worksheet.

    Always use this tool for lease-vs-buy numbers; never calculate them yourself.
    Leave optional inputs out to use the worksheet defaults. Rates are decimals
    (5% = 0.05).

    Args:
        square_feet: Size of the space in square feet.
        rent_per_sf_month: Asking rent in dollars per square foot per month.
        price_per_sf: Purchase price in dollars per square foot.
        triple_net: True if the rent excludes building costs (triple net / NNN).
        tenant_build_out_cost: Build-out costs the tenant pays when leasing.
        purchase_improvements: Improvement costs added to the purchase price.
        annual_rent_increase: Yearly rent increase. Default 0.03.
        down_payment: Down payment share of the price. Default 0.20.
        interest_rate: Annual loan interest rate. Default 0.05.
        loan_years: Loan term in years. Default 25.
        tax_bracket: Combined tax bracket. Default 0.45.
        property_tax_rate: Yearly property tax share of the price. Default 0.011.
    """
    return json.dumps(compare(**locals()))
