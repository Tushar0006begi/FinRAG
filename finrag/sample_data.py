"""Synthetic bank statement generator (Apr 2025 - Mar 2026, Indian context).

Every row carries its TRUE category so the categoriser and analytics can be
tested against known ground truth. The statement deliberately contains:
  * fixed recurring payments (rent, SIP, PPF, ELSS, NPS, LIC, Netflix, Spotify, gym, Jio)
  * variable spending (food delivery, groceries, rides, shopping...)
  * one planted anomaly: a Rs 65,000 laptop (Croma) on 2025-09-14
  * one annual health-insurance premium (Rs 18,000) on 2025-08-02
"""
from __future__ import annotations

import json
import random
from datetime import date
from pathlib import Path

import pandas as pd

MONTHS = [(2025, m) for m in range(4, 13)] + [(2026, m) for m in range(1, 4)]
OPENING_BALANCE = 300_000.0
LAPTOP = (date(2025, 9, 14), "UPI/CROMA ELECTRONICS LAPTOP PURCHASE", 65_000.0)
HEALTH_PREMIUM = (date(2025, 8, 2), "STAR HEALTH INSURANCE PREMIUM", 18_000.0)


def _fixed(rows, y, m):
    d = lambda day: date(y, m, day)
    rows += [
        (d(1), f"NEFT-ACME TECH SOLUTIONS-SALARY {m:02d}/{y}", 0, 85_000, "Salary"),
        (d(3), "NEFT RENT PAYMENT TO R SHARMA", 22_000, 0, "Rent"),
        (d(5), "ACH D- HDFC MUTUAL FUND SIP", 10_000, 0, "Investments"),
        (d(5), "PPF DEPOSIT SBI", 5_000, 0, "Investments"),
        (d(6), "ACH D- AXIS ELSS TAX SAVER SIP", 3_000, 0, "Investments"),
        (d(7), "UPI/NETFLIX.COM/SUBSCRIPTION", 649, 0, "Subscriptions"),
        (d(8), "UPI/SPOTIFY INDIA", 119, 0, "Subscriptions"),
        (d(10), "UPI/CULT FIT GYM MEMBERSHIP", 1_500, 0, "Subscriptions"),
        (d(12), "JIO PREPAID RECHARGE", 599, 0, "Utilities"),
        (d(20), "LIC OF INDIA PREMIUM", 4_000, 0, "Insurance"),
        (d(25), "NPS TIER I CONTRIBUTION", 4_000, 0, "Investments"),
    ]


def _variable(rows, rng, y, m):
    def day():
        return date(y, m, rng.randint(1, 28))

    for _ in range(rng.randint(6, 9)):
        rows.append((day(), f"UPI/SWIGGY/{rng.randint(10**8, 10**9)}", round(rng.uniform(180, 650)), 0, "Food & Dining"))
    for _ in range(rng.randint(2, 4)):
        rows.append((day(), f"UPI/ZOMATO/{rng.randint(10**8, 10**9)}", round(rng.uniform(200, 700)), 0, "Food & Dining"))
    for _ in range(rng.randint(3, 4)):
        rows.append((day(), "UPI/BIGBASKET GROCERIES", round(rng.uniform(600, 2200)), 0, "Groceries"))
    rows.append((day(), "POS DMART", round(rng.uniform(800, 2500)), 0, "Groceries"))
    for _ in range(rng.randint(5, 8)):
        rows.append((day(), f"UPI/UBER INDIA/{rng.randint(10**7, 10**8)}", round(rng.uniform(120, 450)), 0, "Transport"))
    for _ in range(rng.randint(1, 2)):
        rows.append((day(), "POS HP PETROL PUMP", round(rng.uniform(1200, 2500)), 0, "Transport"))
    for _ in range(rng.randint(1, 3)):
        rows.append((day(), "UPI/AMAZON PAY INDIA", round(rng.uniform(400, 3500)), 0, "Shopping"))
    if rng.random() < 0.5:
        rows.append((day(), "UPI/MYNTRA DESIGNS", round(rng.uniform(900, 3000)), 0, "Shopping"))
    for _ in range(rng.randint(0, 2)):
        rows.append((day(), "UPI/APOLLO PHARMACY", round(rng.uniform(200, 1200)), 0, "Health"))
    for _ in range(rng.randint(0, 2)):
        rows.append((day(), "UPI/BOOKMYSHOW", round(rng.uniform(400, 1200)), 0, "Entertainment"))
    rows.append((date(y, m, 15), "BILLDESK MSEB ELECTRICITY", round(rng.uniform(1400, 2600)), 0, "Utilities"))
    if rng.random() < 0.7:
        rows.append((day(), "ATM CASH WITHDRAWAL", float(rng.choice([2000, 3000, 5000])), 0, "Cash"))


def generate(seed: int = 42) -> pd.DataFrame:
    """Return the raw statement with columns:
    Date, Description, Debit, Credit, Balance, true_category."""
    rng = random.Random(seed)
    rows: list[tuple] = []
    for y, m in MONTHS:
        _fixed(rows, y, m)
        _variable(rows, rng, y, m)
        if m in (6, 9, 12, 3):  # quarterly interest credit on last day
            last = date(y, m, 30 if m in (6, 9) else 31)
            rows.append((last, "SAVINGS INTEREST CREDIT", 0, round(rng.uniform(900, 1200), 2), "Interest"))
    rows.append((*LAPTOP[:2], LAPTOP[2], 0, "Shopping"))
    rows.append((*HEALTH_PREMIUM[:2], HEALTH_PREMIUM[2], 0, "Insurance"))
    rows.sort(key=lambda r: (r[0], r[1]))
    balance, out = OPENING_BALANCE, []
    for d, desc, debit, credit, cat in rows:
        balance += credit - debit
        out.append({"Date": d.isoformat(), "Description": desc, "Debit": float(debit) or "",
                    "Credit": float(credit) or "", "Balance": round(balance, 2), "true_category": cat})
    return pd.DataFrame(out)


def main(out_dir: str = "data") -> None:
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    df = generate()
    df.drop(columns="true_category").to_csv(out / "sample_statement.csv", index=False)
    df[["Date", "Description", "true_category"]].to_csv(out / "sample_truth.csv", index=False)
    (out / "sample_facts.json").write_text(json.dumps({
        "planted_anomaly": {"date": LAPTOP[0].isoformat(), "amount": LAPTOP[2]},
        "annual_health_premium": {"date": HEALTH_PREMIUM[0].isoformat(), "amount": HEALTH_PREMIUM[2]},
        "rows": len(df)}, indent=2))
    print(f"wrote {len(df)} transactions to {out/'sample_statement.csv'}")


if __name__ == "__main__":
    main()
