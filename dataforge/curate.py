"""STEP 8a: combine all checks into a score and a verdict for every record."""
import pandas as pd

from dataforge.common import PREPARED, RESULTS, read_csv

PENALTY = {"EMPTY": 100, "GIBBERISH": 100, "TOO_SHORT": 100, "NON_ENGLISH": 60,
           "TOXIC": 60, "DUP_EXACT": 60, "DUP_NEAR": 60, "OFF_DOMAIN": 50,
           "LABEL_SUSPECT": 45, "LABEL_CONFLICT": 35, "SEMANTIC_DUP": 35,
           "LANG_UNSURE": 35, "TOXIC_MAYBE": 35, "LENGTH_ODD": 15, "LABEL_WEAK": 15,
           "PII_REDACTED": 0}
FORCED_DROP = {"EMPTY", "GIBBERISH", "TOO_SHORT", "NON_ENGLISH", "TOXIC", "DUP_EXACT",
               "DUP_NEAR", "OFF_DOMAIN", "LABEL_SUSPECT"}


def decide(reasons):
    """Return (score out of 100, keep / review / drop)."""
    value = max(0, 100 - sum(PENALTY[r] for r in reasons))
    if set(reasons) & FORCED_DROP:
        return value, "drop"
    return value, "keep" if value >= 70 else "review"


def main():
    data = read_csv(RESULTS / "filtered.csv")
    dupes = read_csv(RESULTS / "dedupe.csv").set_index("id")
    sem = read_csv(RESULTS / "semantic.csv").set_index("id")
    members = read_csv(RESULTS / "dedupe.csv").merge(data[["id", "label"]], on="id")
    conflicts = members.groupby("group").label.nunique()
    conflicts = set(conflicts[conflicts > 1].index)

    rows = []
    for r in data.itertuples():
        reasons = [x for x in r.reasons.split("|") if x]
        duplicate_of, similarity = "", ""
        if r.id in dupes.index:
            d = dupes.loc[r.id]
            if d.kind:
                reasons.append(d.kind)
                duplicate_of, similarity = d.group, d.similarity
            if d.group in conflicts:
                reasons.append("LABEL_CONFLICT")
        s = sem.loc[r.id]
        if s.off_domain and "NON_ENGLISH" not in reasons and "EMPTY" not in reasons:
            reasons.append("OFF_DOMAIN")
        if s.semantic_of:
            reasons.append("SEMANTIC_DUP")
            duplicate_of = duplicate_of or s.semantic_of
        if s.label_flag:
            reasons.append(s.label_flag)
        value, verdict = decide(reasons)
        rows.append({"id": r.id, "text": r.text, "label": r.label, "score": value,
                     "verdict": verdict, "reasons": "|".join(reasons),
                     "duplicate_of": duplicate_of, "similarity": similarity,
                     "suggested_label": s.suggested_label, "relevance": s.relevance,
                     "language": r.language, "toxicity": r.toxicity})

    scored = pd.DataFrame(rows)
    scored.to_csv(RESULTS / "scored.csv", index=False)
    print(scored.verdict.value_counts().to_string())

    # How well did each check do against the answer key?
    merged = scored.merge(read_csv(PREPARED / "answer_key.csv"), on="id")
    expected = {"exact_dup": "DUP_", "near_dup": "DUP_|SEMANTIC_DUP",
                "wrong_label": "LABEL_SUSPECT", "broken": "EMPTY|GIBBERISH|TOO_SHORT",
                "off_topic": "OFF_DOMAIN", "non_english": "NON_ENGLISH|LANG_UNSURE",
                "toxic": "TOXIC", "pii": "PII_REDACTED"}
    table = []
    for kind, codes in expected.items():
        flagged = merged.reasons.str.contains(codes)
        planted = merged.planted == kind
        if kind.endswith("_dup"):        # either copy of a pair may be removed
            pairs = merged[planted]
            gone = set(merged[flagged].id)
            caught = sum(a in gone or b in gone for a, b in zip(pairs.id, pairs.source_id))
            precision = None
        else:
            caught = int((flagged & planted).sum())
            precision = round(caught / max(1, int(flagged.sum())), 3)
        table.append({"problem": kind, "planted": int(planted.sum()), "caught": int(caught),
                      "recall": round(caught / max(1, int(planted.sum())), 3),
                      "precision": precision})
    table = pd.DataFrame(table)
    table.to_csv(RESULTS / "evaluation.csv", index=False)
    print(table.to_string(index=False))
    print("STEP 8a OK")


if __name__ == "__main__":
    main()
