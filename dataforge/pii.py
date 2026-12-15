"""Find personal details and replace them with a tag (redaction)."""
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*\w")
CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
PHONE = re.compile(r"(?<!\w)\+\d{1,3}[ -]?\d{5}[ -]?\d{5}\b|\b[6-9]\d{9}\b")


def luhn_ok(number):
    """The check-sum that real payment card numbers pass."""
    digits = [int(c) for c in number][::-1]
    total = sum(digits[0::2])
    total += sum(sum(divmod(2 * d, 10)) for d in digits[1::2])
    return total % 10 == 0


def redact(text):
    """Return (safe text, list of what was found)."""
    found = []

    def hide_card(match):
        digits = re.sub(r"\D", "", match.group())
        if not luhn_ok(digits):
            return match.group()          # just a long number, leave it
        found.append("card")
        return "[CARD]"

    text, n = EMAIL.subn("[EMAIL]", text)
    found += ["email"] * n
    text = CARD.sub(hide_card, text)
    text, n = PHONE.subn("[PHONE]", text)
    found += ["phone"] * n
    return text, found
