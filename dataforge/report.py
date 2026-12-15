"""STEP 8c: report card, versioned export and 2D data map."""
import hashlib
import json
from datetime import date

from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE

from dataforge.common import PREPARED, RESULTS, ROOT, config, read_csv
from dataforge.pii import redact

VERSION = "v1.0.0"


def card(df):
    """Statistics for one dataset. df needs text, label and reasons."""
    def share_without(codes):
        return round(float(100 * (~df.reasons.str.contains(codes)).mean()), 1)

    sizes = df.label.value_counts()
    return {"rows": int(len(df)), "characters": int(df.text.str.len().sum()),
            "unique_%": share_without("DUP_"),
            "clean_%": share_without("EMPTY|GIBBERISH|TOO_SHORT|NON_ENGLISH"),
            "relevant_%": share_without("OFF_DOMAIN"),
            "non_toxic_%": share_without("TOXIC"),
            "labels_not_suspect_%": share_without("LABEL_SUSPECT|LABEL_CONFLICT"),
            "rows_with_pii": int(sum(bool(redact(t)[1]) for t in df.text)),
            "smallest_intent": int(sizes.min()), "largest_intent": int(sizes.max())}


def main():
    scored = read_csv(RESULTS / "scored.csv")
    raw = read_csv(PREPARED / "raw.csv").merge(scored[["id", "reasons"]], on="id")
    curated = scored[scored.verdict == "keep"]
    report = {"before": card(raw), "after": card(curated)}
    with open(RESULTS / "report_card.json", "w") as f:
        json.dump(report, f, indent=2)

    folder = ROOT / "exports" / VERSION
    folder.mkdir(parents=True, exist_ok=True)
    curated[["id", "text", "label", "score"]].to_json(
        folder / "curated.jsonl", orient="records", lines=True, force_ascii=False)
    scored[scored.verdict != "keep"][["id", "text", "label", "score", "verdict", "reasons"]
                                     ].to_json(folder / "rejected.jsonl", orient="records",
                                               lines=True, force_ascii=False)
    manifest = {"version": VERSION, "date": str(date.today()), "settings": config(),
                "curated_rows": int(len(curated)),
                "rejected_or_review_rows": int(len(scored) - len(curated)),
                "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in folder.glob("*.jsonl")}}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Data map: squeeze 384 numbers into 2 so every sentence can be drawn as a dot.
    model = SentenceTransformer(config()["model"])
    vectors = model.encode(list(scored.text), batch_size=64, normalize_embeddings=True)
    points = TSNE(n_components=2, random_state=42, init="pca").fit_transform(vectors)
    scored.assign(x=points[:, 0].round(2), y=points[:, 1].round(2))[
        ["id", "x", "y"]].to_csv(RESULTS / "map.csv", index=False)

    for name in report["before"]:
        print(f"{name:22} {report['before'][name]:>10} -> {report['after'][name]:>10}")
    print("STEP 8c OK")


if __name__ == "__main__":
    main()
