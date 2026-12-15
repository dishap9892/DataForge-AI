"""STEP 8b: the proof. Same model, same exam, only the training data changes."""
import json

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from dataforge.common import PREPARED, RESULTS, config, read_csv
from dataforge.curate import decide

FILTERS = {"duplicates": {"DUP_EXACT", "DUP_NEAR", "SEMANTIC_DUP"},
           "labels": {"LABEL_SUSPECT", "LABEL_WEAK", "LABEL_CONFLICT"},
           "relevance": {"OFF_DOMAIN"}, "language": {"NON_ENGLISH", "LANG_UNSURE"},
           "toxicity": {"TOXIC", "TOXIC_MAYBE"},
           "quality rules": {"EMPTY", "GIBBERISH", "TOO_SHORT", "LENGTH_ODD"}}


def main():
    model = SentenceTransformer(config()["model"])

    def embed(texts):
        return model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                            show_progress_bar=True)

    test = read_csv(PREPARED / "test.csv")
    base = read_csv(PREPARED / "base.csv")
    raw = read_csv(PREPARED / "raw.csv")
    scored = read_csv(RESULTS / "scored.csv")
    test_x, raw_x, safe_x = embed(test.text), embed(raw.text), embed(scored.text)
    truth = test.label.values

    def run(x, labels):
        clf = LogisticRegression(C=10, max_iter=2000).fit(x, labels)
        guesses = clf.predict(test_x)
        info = {"rows": int(len(labels)),
                "accuracy": round(float(accuracy_score(truth, guesses)), 4),
                "macro_f1": round(float(f1_score(truth, guesses, average="macro")), 4)}
        return info, guesses

    filled = (raw.text.str.strip() != "").values
    keep = (scored.verdict == "keep").values
    runs, guesses = {}, {}
    runs["A_base"], _ = run(embed(base.text), base.label)
    runs["B_raw"], guesses["B"] = run(raw_x[filled], raw.label[filled])
    runs["C_curated"], guesses["C"] = run(safe_x[keep], scored.label[keep])

    # D: remove the same number of rows as we did, but at random (5 tries).
    pool = np.where(filled)[0]
    random_runs = []
    for seed in range(5):
        chosen = np.random.default_rng(seed).choice(pool, size=int(keep.sum()), replace=False)
        random_runs.append(run(raw_x[chosen], raw.label.values[chosen])[0])
    runs["D_random"] = {k: round(float(np.mean([r[k] for r in random_runs])), 4)
                        for k in ["rows", "accuracy", "macro_f1"]}

    # E: switch off one filter at a time.
    ablation = {}
    for name, codes in FILTERS.items():
        without = np.array([decide([r for r in reasons.split("|") if r and r not in codes])[1]
                            == "keep" for reasons in scored.reasons])
        without &= filled
        ablation[name] = run(safe_x[without], scored.label[without])[0]
        print("without", name, ablation[name])

    # Confidence interval: resample the test questions 1,000 times.
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(1000):
        i = rng.integers(0, len(truth), len(truth))
        differences.append(f1_score(truth[i], guesses["C"][i], average="macro")
                           - f1_score(truth[i], guesses["B"][i], average="macro"))
    low, high = np.percentile(differences, [2.5, 97.5])

    gain = runs["C_curated"]["macro_f1"] - runs["B_raw"]["macro_f1"]
    damage = runs["A_base"]["macro_f1"] - runs["B_raw"]["macro_f1"]
    result = {"runs": runs, "ablation": ablation, "gain": round(gain, 4),
              "ci_low": round(float(low), 4), "ci_high": round(float(high), 4),
              "recovery": round(gain / damage, 3) if damage > 0 else None}
    with open(RESULTS / "benchmark_full.json", "w") as f:
        json.dump(result, f, indent=2)
    for name, info in runs.items():
        print(name, info)
    print(f"Gain C-B: {gain:.4f}  (95% interval {low:.4f} to {high:.4f})")
    print("Recovery:", result["recovery"])
    print("STEP 8b OK")


if __name__ == "__main__":
    main()
