"""Simple checks for broken and oddly sized text."""


def check_rules(text, cfg):
    text = text.strip()
    if not text:
        return ["EMPTY"]
    letters = sum(c.isalpha() for c in text)
    visible = sum(not c.isspace() for c in text)
    # Hindi vowel marks are not counted as letters, so only judge ASCII text.
    broken = text.isascii() and letters / visible < cfg["min_letter_share"]
    if broken or "�" in text or "&nbsp;" in text or text.startswith(("<", "}")):
        return ["GIBBERISH"]
    words = len(text.split())
    if words < 2:
        return ["TOO_SHORT"]
    if words < cfg["min_words"] or len(text) > cfg["max_chars"]:
        return ["LENGTH_ODD"]
    return []
