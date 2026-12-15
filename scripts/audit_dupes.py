"""Check a random sample of REAL rows that were removed as duplicates."""
from dataforge.common import PREPARED, RESULTS, read_csv

data = read_csv(RESULTS / "filtered.csv").set_index("id")
found = read_csv(RESULTS / "dedupe.csv")
key = read_csv(PREPARED / "answer_key.csv")

planted = key[key.planted.isin(["exact_dup", "near_dup"])]
related = set(planted.id) | set(planted.source_id)
extra = found[(found.kind != "") & ~found.id.isin(related)].merge(key, on="id")
real = extra[extra.planted == "clean"].copy()

real["removed_text"] = data.text.loc[real.id].values
real["kept_text"] = data.text.loc[real.group].values
real["same_label"] = data.label.loc[real.id].values == data.label.loc[real.group].values

print("Real rows removed:", len(real))
print("Same label as the kept row:     ", int(real.same_label.sum()))
print("Different label from kept row:  ", int((~real.same_label).sum()))

sample = real.sample(n=min(40, len(real)), random_state=1)
for n, r in enumerate(sample.itertuples(), 1):
    print(f"\n{n}. similarity {r.similarity}  same label: {r.same_label}")
    print("   REMOVED:", r.removed_text)
    print("   KEPT:   ", r.kept_text)

columns = ["id", "group", "similarity", "same_label", "removed_text", "kept_text"]
sample[columns].to_csv(RESULTS / "dedupe_audit.csv", index=False)
print("\nSample saved to results/dedupe_audit.csv")
