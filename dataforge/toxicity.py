"""Score how abusive each text is, from 0 (fine) to 1 (abusive)."""
from transformers import pipeline


def toxicity_scores(texts):
    model = pipeline("text-classification", model="unitary/toxic-bert")
    scores = []
    for start in range(0, len(texts), 64):            # 64 texts at a time
        batch = [t if t.strip() else "." for t in texts[start:start + 64]]
        outputs = model(batch, top_k=None, truncation=True, function_to_apply="sigmoid")
        for labels in outputs:
            scores.append(next(x["score"] for x in labels if x["label"] == "toxic"))
        print(f"\rToxicity: {len(scores)}/{len(texts)}", end="", flush=True)
    print()
    return scores
