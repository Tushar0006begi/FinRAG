import pytest

pytest.importorskip("pypdf")
reportlab = pytest.importorskip("reportlab")
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from finrag.ingest import load_statement
from finrag.pdf_ingest import parse_pdf_statement


def make_pdf(path, lines, per_page=45):
    c = canvas.Canvas(str(path), pagesize=A4)
    y = 800
    for i, line in enumerate(lines):
        if i and i % per_page == 0:
            c.showPage(); y = 800
        c.setFont("Helvetica", 8); c.drawString(30, y, line); y -= 16
    c.save()


def bank_lines(raw, with_markers=False):
    out = ["ACME BANK  STATEMENT OF ACCOUNT", "Date Description Amount Balance"]
    for r in raw.itertuples():
        d = r.Date[8:] + "/" + r.Date[5:7] + "/" + r.Date[:4]          # dd/mm/yyyy like Indian banks
        debit = r.Debit != ""
        amt = f"{float(r.Debit if debit else r.Credit):,.2f}"
        mark = (" Dr" if debit else " Cr") if with_markers else ""
        out.append(f"{d} {r.Description} {amt}{mark} {float(r.Balance):,.2f}")
    return out


@pytest.mark.parametrize("markers", [False, True])
def test_pdf_roundtrip_matches_csv(tmp_path, raw, df, markers):
    pdf = tmp_path / "stmt.pdf"
    make_pdf(pdf, bank_lines(raw, markers))
    out = load_statement(pdf)
    assert len(out) == len(df) == 479                                   # multi-page, nothing lost
    assert out["debit"].sum() == pytest.approx(df["debit"].sum())
    assert out["credit"].sum() == pytest.approx(df["credit"].sum())
    assert (out["category"].values == df["category"].values).all()
    assert out["date"].min() == df["date"].min()


def test_wrapped_description_is_joined(tmp_path):
    lines = ["01/04/2025 NEFT-ACME TECH SOLUTIONS-SALARY 85,000.00 385,000.00",
             "02/04/2025 UPI/SWIGGY ORDER 283.00 384,717.00",
             "03/04/2025 NEFT RENT PAYMENT TO", "R SHARMA 22,000.00 362,717.00"]
    pdf = tmp_path / "w.pdf"; make_pdf(pdf, lines)
    out = parse_pdf_statement(pdf)
    assert len(out) == 3
    assert "R SHARMA" in out.loc[2, "Description"] and out.loc[2, "Debit"] == 22_000
    assert out.loc[0, "Credit"] == 85_000 and out.loc[1, "Debit"] == 283


def test_unparseable_pdf_raises(tmp_path):
    pdf = tmp_path / "x.pdf"; make_pdf(pdf, ["hello world", "no transactions here"])
    with pytest.raises(ValueError, match="No transactions"):
        parse_pdf_statement(pdf)
