from datetime import date
from rules import check_not_in_future, check_valid_date, check_valid_total


def test_check_valid_date():
    passed, reason = check_valid_date("04/12/2026")
    assert passed is True
    assert "2026-12-04" in reason

    failed, fail_reason = check_valid_date("32/13/2026")
    assert failed is False
    assert "invalid" in fail_reason.lower()


def test_check_not_in_future():
    today = date(2026, 12, 7)

    passed, _ = check_not_in_future("04/12/2026", today=today)
    assert passed is True

    failed, reason = check_not_in_future("25/12/2026", today=today)
    assert failed is False
    assert "future" in reason.lower()


def test_check_valid_total():
    passed, reason = check_valid_total("1,858.50")
    assert passed is True
    assert "1858.50" in reason

    zero_passed, _ = check_valid_total("0.00")
    assert zero_passed is False

    missing_passed, _ = check_valid_total(None)
    assert missing_passed is False