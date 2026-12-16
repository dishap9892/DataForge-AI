"""Build versioned exports (v1.0.0, v1.1.0) and compare them honestly."""
import hashlib
import json
from datetime import date

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from dataforge.common import PREPARED, RESULTS, ROOT, config, read_csv

# Each version is one rule for "which records go into the curated set".
VERSIONS = {
    "v1.0.0": {"policy": "Strict: keep only records that pass every check",
               "verdicts": ["keep"]},
    "v1.1.0": {"policy": "Lenient: also keep records held for human review",
               "verdicts": ["keep", "review"]},
}


def fingerprint(path):
    """SHA-256: a file fingerprint that changes if one character changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    scored = read_csv(RESULTS / "scored.csv")
    test = read_csv(PREPARED / "test.csv")
    model = SentenceTransformer(config()["model"])

    def embed(texts):
        return model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                            show_progress_bar=True)

    test_x = embed(test.text)
    all_x = embed(scored.text)            # embed once, reuse for every version

    summary = []
    for version, rule in VERSIONS.items():
        chosen = scored.verdict.isin(rule["verdicts"]).values
        curated, left_out = scored[chosen], scored[~chosen]

        folder = ROOT / "exports" / version
        folder.mkdir(parents=True, exist_ok=True)
        curated[["id", "text", "label", "score"]].to_json(
            folder / "curated.jsonl", orient="records", lines=True, force_ascii=False)
        left_out[["id", "text", "label", "score", "verdict", "reasons"]].to_json(
            folder / "rejected.jsonl", orient="records", lines=True, force_ascii=False)

        # Same model, same test questions: only the training set differs.
        clf = LogisticRegression(C=10, max_iter=2000).fit(all_x[chosen], curated.label)
        guesses = clf.predict(test_x)
        macro_f1 = round(float(f1_score(test.label, guesses, average="macro")), 4)
        accuracy = round(float(accuracy_score(test.label, guesses)), 4)

        manifest = {"version": version, "date": str(date.today()), "policy": rule["policy"],
                    "included_decisions": rule["verdicts"], "settings": config(),
                    "curated_rows": int(len(curated)), "left_out_rows": int(len(left_out)),
                    "macro_f1": macro_f1,
                    "sha256": {p.name: fingerprint(p) for p in sorted(folder.glob("*.jsonl"))}}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))

        summary.append({"version": version, "policy": rule["policy"],
                        "rows": int(len(curated)), "characters": int(curated.text.str.len().sum()),
                        "accuracy": accuracy, "macro_f1": macro_f1,
                        "fingerprint": manifest["sha256"]["curated.jsonl"][:12]})
        print(version, summary[-1])

    (RESULTS / "versions.json").write_text(json.dumps(summary, indent=2))
    print("STEP 10 OK")


if __name__ == "__main__":
    main()
