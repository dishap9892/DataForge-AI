"""STEP 7: checks that use meaning: off-topic, paraphrase copies, wrong labels."""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from dataforge.common import PREPARED, RESULTS, config, read_csv

REJECTED = {"EMPTY", "GIBBERISH", "TOO_SHORT", "NON_ENGLISH", "TOXIC"}


def relevance(vectors, seed_vectors):
    """Average similarity to the 5 closest trusted banking sentences."""
    similarity = vectors @ seed_vectors.T
    return np.sort(similarity, axis=1)[:, -5:].mean(axis=1)


def label_check(vectors, labels, groups):
    """Judge each row with a model that never saw it (out-of-fold)."""
    labels, groups = np.array(labels), np.array(groups)
    suggested = labels.copy()
    margin = np.zeros(len(labels))
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(vectors, labels, groups):
        model = LogisticRegression(C=10, max_iter=2000).fit(vectors[train], labels[train])
        proba = model.predict_proba(vectors[test])
        position = {name: i for i, name in enumerate(model.classes_)}
        for row, p in zip(test, proba):
            best = int(p.argmax())
            suggested[row] = model.classes_[best]
            given = p[position[labels[row]]] if labels[row] in position else 0.0
            margin[row] = p[best] - given       # how much it prefers another label
    return suggested, margin


def choose(values, truth, grid, above):
    """Pick the cut-off that favours precision (F0.5 score) on the tuning set."""
    best_score, best_cut = -1.0, grid[0]
    for cut in grid:
        flag = values > cut if above else values < cut
        hit = (flag & truth).sum()
        precision = hit / max(1, flag.sum())
        recall = hit / max(1, truth.sum())
        f = 1.25 * precision * recall / max(1e-9, 0.25 * precision + recall)
        if f > best_score:
            best_score, best_cut = f, float(cut)
    return best_cut


def embed(model, texts):
    return model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                        show_progress_bar=True)


def main():
    model = SentenceTransformer(config()["model"])
    seed_vectors = embed(model, read_csv(PREPARED / "trusted_seed.csv").text)

    # 1. Choose cut-offs on the tuning set.
    tune = read_csv(PREPARED / "tune.csv")
    planted = read_csv(PREPARED / "tune_key.csv").set_index("id").planted.loc[tune.id].values
    usable = tune.text.str.strip() != ""
    tune, planted = tune[usable].reset_index(drop=True), planted[usable.values]
    vectors = embed(model, tune.text)
    rel_cut = choose(relevance(vectors, seed_vectors), planted == "off_topic",
                     np.arange(0.20, 0.71, 0.02), above=False)
    keep = ~np.isin(planted, ["off_topic", "broken", "non_english", "toxic"])
    suggested, margin = label_check(vectors[keep], tune.label[keep], np.arange(keep.sum()))
    margin_cut = choose(np.where(suggested != tune.label[keep].values, margin, 0),
                        planted[keep] == "wrong_label", np.arange(0.0, 0.91, 0.05), above=True)
    print(f"Chosen cut-offs: relevance < {rel_cut:.2f}, label margin > {margin_cut:.2f}")

    # 2. Apply them to the raw set.
    data = read_csv(RESULTS / "filtered.csv")
    dupes = read_csv(RESULTS / "dedupe.csv")
    group_of = dict(zip(dupes.id, dupes.group))
    copy_ids = set(dupes[dupes.kind != ""].id)
    problems = [set(r.split("|")) for r in data.reasons]
    vectors = embed(model, data.text)

    rel = relevance(vectors, seed_vectors)
    out = pd.DataFrame({"id": data.id, "relevance": rel.round(3), "off_domain": rel < rel_cut,
                        "suggested_label": "", "label_margin": 0.0, "label_flag": "",
                        "semantic_of": ""})

    alive = np.array([not (p & REJECTED) and i not in copy_ids and not off
                      for p, i, off in zip(problems, data.id, out.off_domain)])
    index = np.where(alive)[0]

    # 3. Same meaning, different words (same label, similarity above 0.95).
    similarity = vectors[index] @ vectors[index].T
    labels = data.label.values[index]
    gone = set()
    for a in range(len(index)):
        if a in gone:
            continue
        for b in np.where(similarity[a, a + 1:] > 0.95)[0] + a + 1:
            if labels[a] == labels[b] and b not in gone:
                gone.add(int(b))
                out.loc[index[b], "semantic_of"] = data.id[index[a]]

    # 4. Suspicious labels.
    groups = [group_of.get(i, i) for i in data.id.values[index]]
    suggested, margin = label_check(vectors[index], labels, groups)
    for row, new, old, m in zip(index, suggested, labels, margin):
        if new != old:
            out.loc[row, ["suggested_label", "label_margin", "label_flag"]] = [
                new, round(float(m), 3),
                "LABEL_SUSPECT" if m > margin_cut else "LABEL_WEAK"]

    out.to_csv(RESULTS / "semantic.csv", index=False)
    print("Off-topic:", int(out.off_domain.sum()))
    print("Paraphrase copies:", int((out.semantic_of != "").sum()))
    print("Suspect labels:", int((out.label_flag == "LABEL_SUSPECT").sum()))
    print("STEP 7 OK")


if __name__ == "__main__":
    main()
