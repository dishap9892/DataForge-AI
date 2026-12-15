"""STEP 5: run PII, rules, language and toxicity checks. Nothing is deleted yet."""
import pandas as pd

from dataforge.common import PREPARED, RESULTS, config, read_csv
from dataforge.language import check_language
from dataforge.pii import redact
from dataforge.rules import check_rules
from dataforge.toxicity import toxicity_scores


def main():
    cfg = config()
    raw = read_csv(PREPARED / "raw.csv")

    safe = [redact(t) for t in raw.text]           # redact BEFORE saving anything
    texts = [s[0] for s in safe]
    toxic = toxicity_scores(texts)

    rows = []
    for row_id, label, text, (_, pii), score in zip(raw.id, raw.label, texts, safe, toxic):
        reasons = check_rules(text, cfg)
        language = "none"
        if not reasons or reasons == ["LENGTH_ODD"]:
            lang_reasons, language = check_language(text, cfg)
            reasons += lang_reasons
        if score >= cfg["toxic_drop"]:
            reasons.append("TOXIC")
        elif score >= cfg["toxic_unsure"]:
            reasons.append("TOXIC_MAYBE")
        if pii:
            reasons.append("PII_REDACTED")
        rows.append({"id": row_id, "text": text, "label": label,
                     "reasons": "|".join(reasons), "language": language,
                     "toxicity": round(float(score), 3)})

    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "filtered.csv", index=False)
    report(out, read_csv(PREPARED / "answer_key.csv"))
    print("STEP 5 OK")


def report(out, key):
    """Compare what we flagged with what we planted."""
    merged = out.merge(key, on="id")
    expected = {"broken": {"EMPTY", "GIBBERISH", "TOO_SHORT"},
                "non_english": {"NON_ENGLISH", "LANG_UNSURE"},
                "toxic": {"TOXIC", "TOXIC_MAYBE"},
                "pii": {"PII_REDACTED"}}
    print("\ncheck        caught/planted   recall   precision")
    for kind, codes in expected.items():
        flagged = merged.reasons.map(lambda r: bool(codes & set(r.split("|"))))
        planted = merged.planted == kind
        caught = int((flagged & planted).sum())
        print(f"{kind:12} {caught:>6}/{int(planted.sum()):<8}  "
              f"{caught / max(1, planted.sum()):>6.2f}   "
              f"{caught / max(1, flagged.sum()):>9.2f}")


if __name__ == "__main__":
    main()
