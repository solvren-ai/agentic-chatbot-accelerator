# ---------------------------------------------------------------------------- #
# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0
# ---------------------------------------------------------------------------- #
"""The calculator must reproduce the Hughes Marino workbook's cached results."""

import json

from shared.lease_vs_purchase import compare, lease_vs_purchase


def test_matches_workbook_default_example():
    out = compare(
        10000, 2.0, 300, tenant_build_out_cost=10000, purchase_improvements=200000
    )
    assert out["lease"]["after_tax_monthly_cost"] == 14178
    assert out["purchase"]["upfront_cash"] == 673280
    assert out["purchase"]["total_monthly_payment"] == 22899
    assert out["purchase"]["monthly_tax_benefit"] == 9955
    assert out["purchase"]["after_tax_monthly_cost"] == 12944
    assert out["monthly_difference_lease_minus_buy"] == 1234


def test_triple_net_adds_running_costs():
    out = compare(10000, 2.0, 300, triple_net=True)
    assert out["lease"]["monthly_rent"] == 25000


def test_tool_returns_json():
    out = json.loads(
        lease_vs_purchase(square_feet=5980, rent_per_sf_month=2.92, price_per_sf=223)
    )
    assert out["purchase"]["upfront_cash"] == 280577
    assert out["lease"]["after_tax_monthly_cost"] == 12306


def test_rejects_inputs_that_would_divide_by_zero():
    import pytest

    for bad in ({"square_feet": 0}, {"interest_rate": 0}, {"loan_years": 0}):
        args = {"square_feet": 1000, "rent_per_sf_month": 2, "price_per_sf": 300} | bad
        with pytest.raises(ValueError):
            compare(**args)


def test_short_loan_is_paid_off_inside_the_ten_years():
    """A 5-year loan: 60 payments, all interest paid, then nothing."""
    out = compare(10000, 2.0, 300, loan_years=5)
    loan, rate = out["purchase"]["loan"], 0.05 / 12
    payment = loan * rate / (1 - (1 + rate) ** -60)
    expected_interest = (payment * 60 - loan) / 120
    assert out["purchase"]["tax_benefit_parts"]["interest"] == round(
        0.45 * expected_interest
    )
    # Mortgage cost averaged over 120 months is half the monthly payment.
    running = 0.011 * 3_000_000 / 12 + 0.5 * 10000
    after = payment * 60 / 120 + running - out["purchase"]["monthly_tax_benefit"]
    assert abs(out["purchase"]["after_tax_monthly_cost"] - after) <= 1


def test_factories_ignore_tool_parameters():
    from shared.base_registry import TOOL_FACTORY_MAP

    assert TOOL_FACTORY_MAP["lease_vs_purchase"](max_results=10) is lease_vs_purchase
    assert TOOL_FACTORY_MAP["web_search"](max_results=10).tool_name == "web_search"
