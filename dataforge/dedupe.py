"""STEP 6: find exact and near duplicates with MinHash + LSH."""
import pandas as pd
from datasketch import MinHash, MinHashLSH

from dataforge.common import PREPARED, RESULTS, normalise, read_csv

# Rows with these problems are already rejected, so they are not compared.
BAD = {"EMPTY", "GIBBERISH", "TOO_SHORT"}


def shingles(text, n=4):
    """Cut text into overlapping pieces of 4 characters."""
    return {text[i:i + n] for i in range(max(1, len(text) - n + 1))}


def jaccard(a, b):
    """Shared pieces divided by all pieces."""
    return len(a & b) / len(a | b)


def find_duplicates(ids, texts, threshold, problems=None):
    """Return a table: each duplicate row, the row it copies, and how similar."""
    problems = problems or [set()] * len(ids)
    parent = list(range(len(ids)))              # union-find: who belongs to whom

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    lsh = MinHashLSH(threshold=max(0.3, threshold - 0.15), num_perm=128)
    pieces, first_seen = {}, {}
    for i, text in enumerate(texts):
        clean = normalise(text)
        if not clean or problems[i] & BAD:
            continue
        pieces[i] = shingles(clean)
        if clean in first_seen:                 # exact copy
            parent[root(i)] = root(first_seen[clean])
            continue
        first_seen[clean] = i
        signature = MinHash(num_perm=128)
        signature.update_batch([p.encode("utf-8") for p in pieces[i]])
        for j in lsh.query(signature):          # likely matches only
            if jaccard(pieces[i], pieces[j]) >= threshold:    # confirm exactly
                parent[root(i)] = root(j)
        lsh.insert(i, signature)

    groups = {}
    for i in pieces:
        groups.setdefault(root(i), []).append(i)

    rows = []
    for members in groups.values():
        # Keep the copy with the fewest other problems (earliest if tied).
        keep = min(members, key=lambda i: (len(problems[i]), i))
        for i in members:
            exact = normalise(texts[i]) == normalise(texts[keep])
            rows.append({"id": ids[i], "group": ids[keep], "size": len(members),
                         "kind": "" if i == keep else ("DUP_EXACT" if exact else "DUP_NEAR"),
                         "similarity": round(jaccard(pieces[i], pieces[keep]), 3)})
    return pd.DataFrame(rows)


def score(found, key):
    """Recall and precision against the answer key, counted per planted copy."""
    removed = set(found[found.kind != ""].id)
    planted = key[key.planted.isin(["exact_dup", "near_dup"])]
    dropped_group = dict(zip(found.id, found.group))
    caught = sum(dropped_group.get(r.id) is not None
                 and dropped_group.get(r.id) == dropped_group.get(r.source_id)
                 for r in planted.itertuples())
    related = set(planted.id) | set(planted.source_id)
    good = len(removed & related)
    return caught / len(planted), good / max(1, len(removed))


def best_threshold():
    """Choose the threshold on the small tuning set, never on the test set."""
    tune = read_csv(PREPARED / "tune.csv")
    key = read_csv(PREPARED / "tune_key.csv")
    results = []
    for t in [0.5, 0.6, 0.7, 0.8, 0.9]:
        recall, precision = score(find_duplicates(list(tune.id), list(tune.text), t), key)
        f1 = 2 * recall * precision / max(1e-9, recall + precision)
        results.append({"threshold": t, "recall": round(recall, 3),
                        "precision": round(precision, 3), "f1": round(f1, 3)})
    table = pd.DataFrame(results)
    print(table.to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "dedupe_tuning.csv", index=False)
    return float(table.loc[table.f1.idxmax(), "threshold"])


def main():
    threshold = best_threshold()
    print("Chosen threshold:", threshold)
    data = read_csv(RESULTS / "filtered.csv")
    problems = [set(r.split("|")) - {""} for r in data.reasons]
    found = find_duplicates(list(data.id), list(data.text), threshold, problems)
    found.to_csv(RESULTS / "dedupe.csv", index=False)
    recall, precision = score(found, read_csv(PREPARED / "answer_key.csv"))
    print("Duplicate rows removed:", int((found.kind != "").sum()))
    print(f"Recall {recall:.2f}  Precision {precision:.2f}")
    print("STEP 6 OK")


if __name__ == "__main__":
    main()
