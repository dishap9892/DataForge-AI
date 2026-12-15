"""Look at the removed rows that were NOT planted copies."""
from dataforge.common import PREPARED, RESULTS, read_csv

data = read_csv(RESULTS / "filtered.csv")
found = read_csv(RESULTS / "dedupe.csv")
key = read_csv(PREPARED / "answer_key.csv")

planted = key[key.planted.isin(["exact_dup", "near_dup"])]
related = set(planted.id) | set(planted.source_id)
extra = found[(found.kind != "") & ~found.id.isin(related)].merge(key, on="id")

print("Extra removals:", len(extra))
print("\nWhat those rows really are:")
print(extra.planted.value_counts().to_string())
print("\nMatch type:")
print(extra.kind.value_counts().to_string())

text = dict(zip(data.id, data.text))
label = dict(zip(data.id, data.label))
examples = extra[(extra.planted == "clean") & (extra.kind == "DUP_NEAR")]
print("\nExamples of real rows treated as copies:")
for r in examples.head(8).itertuples():
    print(f"\nREMOVED: {text[r.id]}   [{label[r.id]}]")
    print(f"KEPT:    {text[r.group]}   [{label[r.group]}]")
