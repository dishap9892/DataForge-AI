"""STEP 4: train the same classifier on clean and on messy data, then compare."""
import json

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from dataforge.common import PREPARED, RESULTS, config, read_csv


def embed(model, texts):
    """Turn sentences into lists of numbers that capture their meaning."""
    return model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                        show_progress_bar=True)


def evaluate(model, train, test_vectors, test_labels):
    """Train on `train`, take the exam on the test set."""
    train = train[train.text.str.strip() != ""]        # empty rows cannot be learnt
    classifier = LogisticRegression(C=10, max_iter=2000)
    classifier.fit(embed(model, train.text), train.label)
    guesses = classifier.predict(test_vectors)
    return {"rows": len(train),
            "accuracy": round(float(accuracy_score(test_labels, guesses)), 4),
            "macro_f1": round(float(f1_score(test_labels, guesses, average="macro")), 4)}


def main():
    model = SentenceTransformer(config()["model"])
    test = read_csv(PREPARED / "test.csv")
    test_vectors = embed(model, test.text)

    results = {}
    for name, file in [("A_unpolluted_base", "base.csv"), ("B_raw", "raw.csv")]:
        results[name] = evaluate(model, read_csv(PREPARED / file), test_vectors, test.label)
        print(name, results[name])

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "benchmark.json", "w") as f:
        json.dump(results, f, indent=2)
    gap = results["A_unpolluted_base"]["macro_f1"] - results["B_raw"]["macro_f1"]
    print(f"Damage done by the noise (macro-F1, A minus B): {gap:.4f}")
    print("STEP 4 OK")


if __name__ == "__main__":
    main()
