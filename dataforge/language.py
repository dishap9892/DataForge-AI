"""Is the text English?"""
from lingua import Language, LanguageDetectorBuilder

detector = LanguageDetectorBuilder.from_languages(
    Language.ENGLISH, Language.FRENCH, Language.SPANISH, Language.GERMAN,
    Language.PORTUGUESE, Language.ITALIAN, Language.HINDI,
).build()


def check_language(text, cfg):
    """Return (reason codes, detected language)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return [], "none"
    # Step 1: look at the alphabet. Codes above 0x24F are not Latin letters.
    if sum(ord(c) > 0x24F for c in letters) / len(letters) > 0.5:
        return ["NON_ENGLISH"], "non-latin"
    # Step 2: for Latin letters, ask the language detector.
    best = detector.compute_language_confidence_values(text)[0]
    name = best.language.name.lower()
    if name == "english":
        return [], name
    if best.value >= cfg["non_english_drop"]:
        return ["NON_ENGLISH"], name
    if best.value >= cfg["non_english_unsure"]:
        return ["LANG_UNSURE"], name
    return [], name
