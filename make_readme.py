"""STEP 9: write README.md using the REAL numbers from your results."""
import json

from dataforge.common import RESULTS, ROOT, read_csv

DEMO_LINK = "PASTE-LIVE-DEMO-LINK"
VIDEO_LINK = "PASTE-VIDEO-LINK"

bench = json.loads((RESULTS / "benchmark_full.json").read_text())
runs = bench["runs"]
results = "\n".join(f"| {k} | {v['rows']} | {v['accuracy']:.2%} | {v['macro_f1']:.2%} |"
                    for k, v in runs.items())
checks = "\n".join(f"| {r.problem} | {r.planted} | {r.caught} | {r.recall} | {r.precision} |"
                   for r in read_csv(RESULTS / "evaluation.csv").itertuples())

text = f"""# DataForge-AI
A21 Training-Data Curation and Quality Scorer: cleans a text dataset, scores every record,
explains each decision and tests whether curation helped.

[Live demo]({DEMO_LINK}) | [3-minute video]({VIDEO_LINK})
If the demo is asleep, click the wake-up button.

## Results (same classifier, same untouched test set)
| Run | Training rows | Accuracy | Macro-F1 |
|---|---|---|---|
{results}

Curated minus raw: {bench['gain'] * 100:+.2f} macro-F1 points
(95% interval {bench['ci_low'] * 100:+.2f} to {bench['ci_high'] * 100:+.2f}).

## Per-check accuracy on planted problems
| Problem | Planted | Caught | Recall | Precision |
|---|---|---|---|---|
{checks}

## How it works
PII redaction, quality rules, language, toxicity, MinHash duplicates, relevance,
paraphrase and label checks, then a 0-100 score and keep / review / drop.
The classifier is logistic regression on all-MiniLM-L6-v2 embeddings. No language model
is fine-tuned.

## Setup
    py -3.11 -m venv .venv
    .venv\\Scripts\\activate
    pip install -r requirements-pipeline.txt
    python -m dataforge.make_noise
    python -m dataforge.run_filters
    python -m dataforge.dedupe
    python -m dataforge.semantic
    python -m dataforge.curate
    python -m dataforge.benchmark_full
    python -m dataforge.report
    pip install -r requirements.txt
    streamlit run app.py

## Data
BANKING77 by PolyAI, CC BY 4.0, https://github.com/PolyAI-LDN/task-specific-datasets
Noise (copies, wrong labels, junk, off-topic, other languages, abuse, fake PII) is synthetic.

## Assumptions
English banking queries with one label each. Other languages are removed.
Scores and penalties are product choices. Review rows are held out of the curated set.

## Trade-offs
Results are precomputed so the demo is fast; live uploads get lite checks only.
MinHash is fast and explainable but misses paraphrases. Regex PII detection is simple.

## Limitations
Planted noise is tidier than real noise. The dataset has natural duplicates and label
errors, which count against precision. Names and addresses are not detected.
One dataset, one classifier.

## Pricing idea (untested proposal)
Free: up to 10,000 records. Team: up to 500,000 records a month, INR 2,999.
Private deployment: custom quote. The prototype has not been tested at Team scale.

## Reference products studied
DatologyAI (cleaning, contamination removal), Cleanlab (label and data issues),
Snorkel (rule functions), Argilla (human review of records).

## AI tools used
Claude (Anthropic) wrote the project plan, the code and the draft of this README.
I set up the environment, ran every step and checked the results.
All numbers above come from running this code.
"""
(ROOT / "README.md").write_text(text, encoding="utf-8")
print("README.md written")
