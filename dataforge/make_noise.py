"""STEP 3: build a messy dataset on purpose, and remember every planted problem.

Because WE add the problems, we can later measure how many the pipeline catches.
"""
import random

import pandas as pd

from dataforge.common import PREPARED, config, normalise
from dataforge.load import load

# How many problem rows of each kind go into the main raw set.
COUNTS = {"exact_dup": 500, "near_dup": 600, "wrong_label": 500, "broken": 200,
          "off_topic": 250, "non_english": 150, "toxic": 100, "pii": 150}

BROKEN = ["", "   ", "@@@###$$$", "<div class=", "&nbsp;&nbsp;&nbsp;", "?????????",
          "0000 1111 2222", "}{][()", "��� ��", "</p></p></p>"]

# Off-topic sentences are built from parts.
TOPIC_START = ["The weather", "My football team", "This pasta recipe", "The new movie",
               "Our garden", "The train journey", "My cat", "The science exam"]
TOPIC_MIDDLE = ["was really", "turned out", "has been", "seems", "looked"]
TOPIC_END = ["wonderful today", "quite boring this week", "better than expected",
             "rather strange lately", "very relaxing last night", "a bit too long"]

FOREIGN_START = ["नमस्ते,", "कृपया बताइए,", "Bonjour,", "S'il vous plaît,", "Hola,",
                 "Por favor,"]
FOREIGN_BODY = {
    0: ["मेरा कार्ड कब आएगा", "मेरा पैसा खाते में नहीं आया", "मुझे अपना पिन बदलना है",
        "मेरा भुगतान विफल हो गया", "मैं अपना खाता बंद करना चाहता हूँ"],
    1: ["où est ma nouvelle carte", "mon virement n'est pas encore arrivé",
        "je voudrais changer mon code secret", "mon paiement a été refusé",
        "comment puis-je fermer mon compte"],
    2: ["dónde está mi tarjeta nueva", "mi transferencia todavía no ha llegado",
        "quiero cambiar mi número secreto", "mi pago fue rechazado",
        "cómo puedo cerrar mi cuenta"],
}
FOREIGN_END = ["", "?", " gracias", " merci", " धन्यवाद", " !"]

INSULTS = ["you useless idiots", "you stupid morons", "this is garbage you clowns",
           "shut up and listen you idiot", "you are all pathetic losers",
           "what a dumb worthless bank you fools"]
QUESTIONS = ["where is my card", "why was my payment declined", "give me my money back",
             "why is my transfer still pending", "unblock my pin now",
             "why was I charged twice", "how do I close this account"]


def split(train, test, seed):
    """Remove test look-alikes (leakage guard), then cut train into parts."""
    test_texts = set(test.text.map(normalise))
    leaked = train.text.map(normalise).isin(test_texts)
    print("Leakage guard removed", int(leaked.sum()), "training rows")
    pool = train[~leaked].sample(frac=1, random_state=seed)

    # Base: 5,000 rows with the same share of every intent.
    share = 5000 / len(pool)
    base = pool.groupby("label", group_keys=False).sample(frac=share, random_state=seed)
    spare = pool.drop(base.index)
    if len(base) < 5000:                       # rounding can leave us a few short
        base = pd.concat([base, spare.iloc[:5000 - len(base)]])
    base = base.sample(n=5000, random_state=seed)
    rest = pool.drop(base.index)
    return {
        "base": base.reset_index(drop=True),
        "noise": rest.iloc[:500].reset_index(drop=True),
        "tuning": rest.iloc[500:2000].reset_index(drop=True),
        "seed": rest.iloc[2000:2300].reset_index(drop=True),
    }


def make_near_copy(text, rng):
    """Change a sentence slightly, the way real near-duplicates differ."""
    choice = rng.randrange(4)
    if choice == 0:
        new = text.upper() + " !!"
    elif choice == 1:
        new = text.rstrip("?.! ") + " please"
    elif choice == 2:
        new = "Hi, " + text
    else:  # typo: remove one letter
        i = rng.randrange(1, max(2, len(text) - 1))
        new = text[:i] + text[i + 1:]
    return new


def wrong_label(true_label, labels, rng, similar):
    """Pick a wrong intent. 'similar' picks one whose name shares words."""
    others = [x for x in labels if x != true_label]
    if similar:
        words = set(true_label.lower().split("_"))
        overlap = {x: len(words & set(x.lower().split("_"))) for x in others}
        best = max(overlap.values())
        if best > 0:
            others = [x for x in others if overlap[x] == best]
    return rng.choice(others)


def fake_pii(i, rng):
    """Obviously fake personal details. Never use real ones."""
    return rng.choice([
        f" my email is user{i}@example.com",
        f" call me on +91 00000 {10000 + i}",
        " my card number is 4111 1111 1111 1111",
    ])


def add_noise(base, noise_pool, counts, seed):
    """Return (messy data, answer key)."""
    rng = random.Random(seed)
    labels = sorted(base.label.unique())
    rows = [{"key": f"b{i}", "text": r.text, "label": r.label, "planted": "clean",
             "source": ""} for i, r in enumerate(base.itertuples())]

    # Fake personal details are added INTO some existing rows.
    pii_rows = rng.sample(range(len(rows)), counts["pii"])
    for n, i in enumerate(pii_rows):
        rows[i]["text"] += fake_pii(n, rng)
        rows[i]["planted"] = "pii"
    untouched = [r for r in rows if r["planted"] == "clean"]

    def add(kind, text, label, source=""):
        rows.append({"key": f"n{len(rows)}", "text": text, "label": label,
                     "planted": kind, "source": source})

    for src in rng.sample(untouched, counts["exact_dup"]):
        add("exact_dup", src["text"], src["label"], src["key"])
    for src in rng.sample(untouched, counts["near_dup"]):
        add("near_dup", make_near_copy(src["text"], rng), src["label"], src["key"])
    for n, r in enumerate(noise_pool.iloc[:counts["wrong_label"]].itertuples()):
        add("wrong_label", r.text, wrong_label(r.label, labels, rng, similar=n % 2 == 1))
    for _ in range(counts["broken"]):
        add("broken", rng.choice(BROKEN), rng.choice(labels))
    for _ in range(counts["off_topic"]):
        text = " ".join(rng.choice(p) for p in (TOPIC_START, TOPIC_MIDDLE, TOPIC_END))
        add("off_topic", text, rng.choice(labels))
    for _ in range(counts["non_english"]):
        lang = rng.randrange(3)
        start = FOREIGN_START[lang * 2 + rng.randrange(2)]
        text = f"{start} {rng.choice(FOREIGN_BODY[lang])}{rng.choice(FOREIGN_END[:2])}"
        add("non_english", text, rng.choice(labels))
    for _ in range(counts["toxic"]):
        add("toxic", f"{rng.choice(INSULTS)}, {rng.choice(QUESTIONS)}", rng.choice(labels))

    # Shuffle, then give neutral ids so the id never reveals the problem.
    rng.shuffle(rows)
    new_id = {r["key"]: f"r{i:05d}" for i, r in enumerate(rows)}
    data = pd.DataFrame([{"id": new_id[r["key"]], "text": r["text"],
                          "label": r["label"]} for r in rows])
    key = pd.DataFrame([{"id": new_id[r["key"]], "planted": r["planted"],
                         "source_id": new_id.get(r["source"], "")} for r in rows])
    return data, key


def main():
    seed = config()["seed"]
    test = load("test.csv")
    parts = split(load("train.csv"), test, seed)
    PREPARED.mkdir(parents=True, exist_ok=True)

    raw, key = add_noise(parts["base"], parts["noise"], COUNTS, seed)
    # A separate, smaller messy set for choosing thresholds.
    small = {name: n // 5 for name, n in COUNTS.items()}
    tune, tune_key = add_noise(parts["tuning"].iloc[:1200],
                               parts["tuning"].iloc[1200:], small, seed + 1)

    files = {"base": parts["base"], "trusted_seed": parts["seed"], "test": test,
             "raw": raw, "answer_key": key, "tune": tune, "tune_key": tune_key}
    for name, df in files.items():
        df.to_csv(PREPARED / f"{name}.csv", index=False)

    print("Base rows:", len(parts["base"]))
    print("Raw rows:", len(raw))
    print(key.planted.value_counts().to_string())
    print("STEP 3 OK")


if __name__ == "__main__":
    main()
