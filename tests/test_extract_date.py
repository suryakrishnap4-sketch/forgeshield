from extract_date import extract_date_from_text


def test_extracts_slash_date():
    receipt_text = "SRI VENKATESWARA MART\nDATE: 04/12/2026\nTOTAL Rs. 1,858.50"
    assert extract_date_from_text(receipt_text) == "04/12/2026"


def test_extracts_iso_and_month_name_dates():
    iso_text = "INVOICE #402\nIssued: 2026-12-07\nAMOUNT: INR 500.00"
    month_text = "UDUPI TIFFIN CENTER\nDate: 07 Dec 2026\nTOTAL: 240.00"

    assert extract_date_from_text(iso_text) == "2026-12-07"
    assert extract_date_from_text(month_text) == "07 Dec 2026"


def test_returns_none_when_no_date_present():
    no_date_text = "THANK YOU FOR SHOPPING WITH US\nTOTAL: Rs. 250.00"
    assert extract_date_from_text(no_date_text) is None