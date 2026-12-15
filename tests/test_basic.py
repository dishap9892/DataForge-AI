"""Small automatic checks. Run with:  python -m pytest"""
from dataforge.curate import decide
from dataforge.dedupe import find_duplicates
from dataforge.pii import redact


def test_email_and_card_are_hidden():
    text, found = redact("mail a.b@example.com card 4111 1111 1111 1111")
    assert text == "mail [EMAIL] card [CARD]"
    assert found == ["email", "card"]


def test_ordinary_long_number_is_left_alone():
    assert redact("reference 1234567890123456")[1] == []


def test_copy_is_found():
    found = find_duplicates(["a", "b"], ["Where is my card?", "where is my card"], 0.7)
    assert (found.kind == "DUP_EXACT").sum() == 1


def test_clean_row_scores_100():
    assert decide([]) == (100, "keep")


def test_duplicate_is_dropped():
    assert decide(["DUP_NEAR"]) == (40, "drop")
