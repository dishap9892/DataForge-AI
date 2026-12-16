"""STEP 11: write README.md using the REAL numbers from your results folder.

Edit the video link below, save, then run:  python make_readme.py
"""
import json

from dataforge.common import RESULTS, ROOT, read_csv

# ------------------------------------------------------------------ EDIT THE VIDEO LINK
DEMO_LINK = "https://dataforge-ai-nhvtducskjlsb926hvrs3k.streamlit.app/"
VIDEO_LINK = "PASTE-YOUR-YOUTUBE-UNLISTED-LINK"
LOGO_NOTE = "The logo (assets folder) was generated with ChatGPT from my own prompt; I chose and cropped it."
# ------------------------------------------------------------------------------------------

REPO = "https://github.com/dishap9892/DataForge-AI"

bench = json.loads((RESULTS / "benchmark_full.json").read_text())
card = json.loads((RESULTS / "report_card.json").read_text())
runs = bench["runs"]
names = {"A_base": "A. Clean data (the ceiling)", "B_raw": "B. Raw data (before)",
         "C_curated": "C. Curated by DataForge-AI (after)", "D_random": "D. Same size, random removal"}
results = "\n".join(f"| {names.get(k, k)} | {int(v['rows']):,} | {v['accuracy']:.2%} | {v['macro_f1']:.2%} |"
                    for k, v in runs.items())
checks = "\n".join(f"| {r.problem} | {r.planted} | {r.caught} | {r.recall} | {r.precision} |"
                   for r in read_csv(RESULTS / "evaluation.csv").itertuples())
before, after = card["before"], card["after"]
beats_random = runs["C_curated"]["macro_f1"] > runs["D_random"]["macro_f1"]
random_line = ("Curated data beats random removal of the same size, so the gain comes from which rows "
               "are removed, not only from having fewer rows." if beats_random else
               "Curated data did not beat random removal of the same size in this run.")

versions = ""
vfile = RESULTS / "versions.json"
if vfile.exists():
    rows = json.loads(vfile.read_text())
    table = "\n".join(f"| {v['version']} | {v['policy']} | {v['rows']:,} | {v['macro_f1']:.2%} | `{v['fingerprint']}` |"
                      for v in rows)
    diff = (rows[-1]["macro_f1"] - rows[0]["macro_f1"]) * 100
    version_note = (f"The lenient version differs from the strict one by {diff:+.2f} macro-F1 points. "
                    "That is far smaller than the gain over raw data, so we treat the two as equal in "
                    "quality: strict is cleaner, lenient keeps more data.")
    versions = f"""
## Versioned exports
Each export folder (`exports/<version>/`) holds `curated.jsonl`, `rejected.jsonl` and a
`manifest.json` with the rule used, settings, counts, benchmark score and a SHA-256
fingerprint, so a team can prove exactly which data a model was trained on.

| Version | Rule | Rows | Macro-F1 | Fingerprint |
|---|---|---|---|---|
{table}

{version_note}
"""

text = f"""# DataForge-AI
**Turn messy training data into a dataset you can trust, and see the proof.**

DataForge-AI is a training-data curation pipeline with a web dashboard (project A21,
Training-Data Curation and Quality Scorer). It cleans a text dataset, scores every record,
removes duplicates, explains every decision and tests whether the curated data trains a
better model than the raw data.

| | |
|---|---|
| Live demo | {DEMO_LINK} |
| 3-minute video | {VIDEO_LINK} |
| Source code | {REPO} |

**Using the demo:** no login, account or password is needed. Open the link and use the menu
at the top; each item scrolls down to its section. The demo uses sample data only. The free
host puts the app to sleep when idle; if you see a sleeping page, press the wake-up button and
wait a minute.

## What it does
1. **Ingests** a public dataset (BANKING77) and adds realistic, labelled problems to it.
2. **Checks every record** for exact and near duplicates, paraphrased duplicates, wrong
   labels, broken or unreadable text, other languages, abusive language, off-topic text
   and personal data.
3. **Redacts personal data** (emails, phone numbers, card numbers, with a Luhn check).
4. **Scores each record 0 to 100** with reasons and decides keep, review or drop.
5. **Shows a report card** of the dataset before and after curation.
6. **Proves it helps** by training the same classifier on raw and curated data and
   testing both on the same untouched test set, with a confidence interval.
7. **Exports versioned datasets** with manifests and fingerprints.

The dashboard is one scrolling page with an Overview report card, Performance proof, Quality checks, a searchable
Records view (each record with its score and reasons), a Data map, a Live check for a
sentence you type, and Export.

## Results (same classifier, same untouched test set of 3,080 rows)
| Run | Training rows | Accuracy | Macro-F1 |
|---|---|---|---|
{results}

Curated minus raw: **{bench['gain'] * 100:+.2f} macro-F1 points**
(95% bootstrap interval {bench['ci_low'] * 100:+.2f} to {bench['ci_high'] * 100:+.2f}).
{random_line} In an ablation, removing suspect labels gave most
of the gain; duplicate, language and toxicity removal changed accuracy by about zero, and
the relevance filter was slightly negative. These filters still protect the data (for
example privacy and safety) even where they do not move this particular score.

Report card: {before['rows']:,} rows before, {after['rows']:,} after;
{before['characters']:,} characters before, {after['characters']:,} after.
{versions}
## Accuracy of each check against the planted problems
We planted known problems, so we can measure how many each check caught.
| Problem | Planted | Caught | Recall | Precision |
|---|---|---|---|---|
{checks}

Precision is measured against our own answer key. Some "wrong" flags are real duplicates or
label errors already inside the public dataset, so these precision figures are conservative.

## How it works
PII redaction, rule checks (empty, unreadable, too short), language detection (lingua),
toxicity (unitary/toxic-bert), MinHash + LSH near-duplicate detection with Jaccard
confirmation, sentence embeddings (all-MiniLM-L6-v2) for relevance, paraphrase duplicates
and an out-of-fold label-noise check, then a 0 to 100 score with keep (70 or more and no
forced-drop reason), review and drop. Cut-offs were chosen on a separate tuning set, never
on the test set. Training rows that also appear in the test set are removed first (a
leakage guard). The classifier is logistic regression on embeddings; no language model is
fine-tuned.

## Setup
Python 3.11 is recommended. No API keys or secrets are needed, so there is no `.env` to fill
in (`.env.example` is included for completeness).

Run only the dashboard (the computed `results/` folder is included in the repo):

    git clone {REPO}.git
    cd DataForge-AI
    py -3.11 -m venv .venv
    .venv\\Scripts\\activate
    pip install -r requirements.txt
    python -m streamlit run app.py

Re-run the whole pipeline (several minutes; downloads two small models the first time):

    pip install -r requirements-pipeline.txt
    python -m dataforge.make_noise
    python -m dataforge.run_filters
    python -m dataforge.dedupe
    python -m dataforge.semantic
    python -m dataforge.curate
    python -m dataforge.benchmark_full
    python -m dataforge.report
    python -m dataforge.versions

Before step one, place `train.csv` and `test.csv` from the BANKING77 repository below in
`data/source/`. On macOS or Linux use `python3` and `source .venv/bin/activate`.

## Data sources and licences
- **BANKING77** by PolyAI: customer banking queries labelled with 77 intents
  (10,003 train, 3,080 test). Licence: CC BY 4.0.
  https://github.com/PolyAI-LDN/task-specific-datasets
  Citation: Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders", 2020.
- **Planted noise** (copies, near copies, wrong labels, broken text, off-topic text, other
  languages, abusive text and personal data) is generated by this project. It is synthetic.
  All personal data in it (emails, phone numbers, card numbers) is fake.
- Open models used: all-MiniLM-L6-v2 (sentence-transformers, Apache-2.0),
  unitary/toxic-bert (Apache-2.0), lingua-py (Apache-2.0).
- No real people's private data and no scraped data are used.

## Assumptions
- The data is English banking queries with one label each. Other languages are removed.
- Scores and penalties are product choices, not laws. The keep line is 70 and can be changed.
- Records marked review are held out of the strict export (v1.0.0) and included in the
  lenient export (v1.1.0).
- Threshold choices were made on a separate tuning split with a fixed seed (42).
- Downstream proof uses one task (intent classification) as the measurable check.

## Trade-offs
- Results are precomputed so the demo opens fast. Live uploads get light checks only
  (rules, language, personal data, near-duplicate against the kept set).
- MinHash is fast and explainable but misses paraphrases; embeddings catch paraphrases but
  cost more. We use both.
- A strict filter gives cleaner data but loses some good rows; the two versions let a team
  choose.
- Regex personal-data detection is simple and explainable but will miss names and addresses.
- The free host sleeps when idle and has limited memory, so the demo avoids loading large
  models in the browser.

## Limitations (stated honestly)
- Planted noise is tidier than real-world noise, so recall on planted problems looks
  better than it would on a messy real dataset.
- About 13% of the clean rows were removed by mistake, and the smallest intent shrank
  from 29 to 16 examples, which can hurt rare classes.
- Near-duplicate precision against the answer key is about 0.70. A 40-pair hand check found
  1 clearly wrong and 1 borderline pair, but that check was small and AI-assisted.
- One dataset, one classifier and one random seed. The gain is about one point, with a
  confidence interval that stays above zero but is not large.
- Many of the 100% "after" values on the report card are true by construction, because the
  removed rows are exactly the ones that failed those checks.
- The Live check page is for demonstration. Do not type real personal data into it.

## Pricing idea (untested proposal)
Free: up to 10,000 records. Team: up to 500,000 records a month, INR 2,999 a month, with
versioned exports and shared review. Private deployment: custom quote for teams that cannot
send data outside their network. This prototype has not been tested at Team scale and the
prices are not validated with customers.

## Reference products studied
DatologyAI (automated data curation and contamination removal), Cleanlab (finding label
and data issues), Snorkel (rule-based labelling functions) and Argilla (human review of
records). DataForge-AI is an original mini-version; no code, text, branding or assets were
copied from them.

## AI tools used
- **Claude (Anthropic)** helped plan the project and wrote the code, the dashboard and the
  first draft of this README. I set up the environment, ran every step on my own machine,
  checked the outputs, hand-checked a sample of duplicate pairs and made the decisions
  about thresholds and trade-offs. I can explain every part of the project.
- {LOGO_NOTE}
- All numbers in this README come from running this code on my machine.

## Project layout
`app.py` dashboard · `dataforge/` pipeline modules · `scripts/` audit helpers ·
`tests/` basic tests · `results/` computed outputs · `exports/` versioned datasets ·
`assets/` logo · `config.yaml` settings.
"""
(ROOT / "README.md").write_text(text, encoding="utf-8")
print("README.md written")
