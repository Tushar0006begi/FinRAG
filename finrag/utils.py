"""Small shared helpers."""
from __future__ import annotations

import calendar

MONTH_NAMES = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
MONTH_NAMES.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
MONTH_NAMES["sept"] = 9


def fmt_inr(x: float, decimals: int = 0) -> str:
    """Format a number with Indian digit grouping: 150000 -> ₹1,50,000."""
    x = float(x)
    neg = x < 0
    x = abs(round(x, decimals))
    whole, _, frac = f"{x:.{decimals}f}".partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts: list[str] = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    out = "₹" + whole + (("." + frac) if decimals else "")
    return "-" + out if neg else out


def month_label(month: str) -> str:
    """'2026-03' -> 'March 2026'; '2026' -> '2026'."""
    if len(month) == 7 and month[4] == "-":
        return f"{calendar.month_name[int(month[5:])]} {month[:4]}"
    return month
