"""DataForge-AI dashboard. It only READS saved results, so it loads fast."""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from dataforge.common import RESULTS, ROOT, config, normalise, read_csv
from dataforge.dedupe import jaccard, shingles
from dataforge.pii import redact
from dataforge.rules import check_rules

st.set_page_config(page_title="DataForge-AI", layout="wide")
TEAL, AMBER, GREY = "#0F766E", "#B45309", "#94A3B8"


@st.cache_data
def load():
    def js(name):
        return json.loads((RESULTS / name).read_text())
    scored = read_csv(RESULTS / "scored.csv")
    return (scored, js("benchmark_full.json"), js("report_card.json"),
            read_csv(RESULTS / "evaluation.csv"), read_csv(RESULTS / "map.csv"))


scored, bench, card, evaluation, points = load()
runs = bench["runs"]

st.title("DataForge-AI")
st.caption("A21 Training-Data Curation and Quality Scorer | BANKING77 (PolyAI, CC BY 4.0) "
           "plus synthetic noise | all planted personal data is fake")
tabs = st.tabs(["Overview", "Proof", "Filters", "Explorer", "Data map", "Try it", "Export"])

with tabs[0]:
    a, b, c, d = st.columns(4)
    a.metric("Rows kept", f"{card['after']['rows']:,}", f"of {card['before']['rows']:,}",
             delta_color="off")
    b.metric("Macro-F1, curated", f"{runs['C_curated']['macro_f1']:.1%}",
             f"{bench['gain'] * 100:+.2f} points vs raw")
    c.metric("Versus random removal",
             f"{(runs['C_curated']['macro_f1'] - runs['D_random']['macro_f1']) * 100:+.2f} pts")
    d.metric("Rows with personal data redacted",
             int(scored.reasons.str.contains("PII_REDACTED").sum()))
    if bench["ci_low"] > 0:
        st.success("Curated data beat raw data, and the 95% interval is above zero.")
    else:
        st.warning("The improvement is not clearly proven: the 95% interval includes zero.")
    stages = [("Raw", len(scored))]
    left = scored
    for name, codes in [("after quality rules", "EMPTY|GIBBERISH|TOO_SHORT"),
                        ("after language and toxicity", "NON_ENGLISH|TOXIC"),
                        ("after duplicates", "DUP_"), ("after relevance", "OFF_DOMAIN"),
                        ("after labels", "LABEL_SUSPECT")]:
        left = left[~left.reasons.str.contains(codes)]
        stages.append((name, len(left)))
    stages.append(("curated (review rows held)", int((scored.verdict == "keep").sum())))
    st.plotly_chart(px.funnel(pd.DataFrame(stages, columns=["stage", "rows"]), x="rows",
                              y="stage", color_discrete_sequence=[TEAL],
                              title="Where the rows went"))
    st.subheader("Dataset report card")
    st.dataframe(pd.DataFrame(card).rename(columns={"before": "Before", "after": "After"}))

with tabs[1]:
    names = {"A_base": "A: clean base", "B_raw": "B: raw (noisy)",
             "C_curated": "C: curated", "D_random": "D: random removal"}
    table = pd.DataFrame([{"run": names[k], **v} for k, v in runs.items()])
    fig = px.bar(table, x="run", y="macro_f1", color="run", text="macro_f1",
                 color_discrete_sequence=[GREY, AMBER, TEAL, GREY],
                 title="Macro-F1 on the same untouched test set")
    fig.update_yaxes(range=[max(0, table.macro_f1.min() - 0.03), table.macro_f1.max() + 0.01])
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig)
    st.caption("The vertical axis does not start at zero, to make small gaps visible.")
    st.write(f"Curated minus raw: **{bench['gain'] * 100:+.2f} points** "
             f"(95% interval {bench['ci_low'] * 100:+.2f} to {bench['ci_high'] * 100:+.2f}). "
             f"Share of noise damage recovered: "
             f"**{'n/a' if bench['recovery'] is None else format(bench['recovery'], '.0%')}**")
    st.dataframe(table, hide_index=True)
    ablation = pd.DataFrame([{"filter": k,
                              "points lost without it":
                              round((runs["C_curated"]["macro_f1"] - v["macro_f1"]) * 100, 2)}
                             for k, v in bench["ablation"].items()])
    st.plotly_chart(px.bar(ablation, x="points lost without it", y="filter", orientation="h",
                           color_discrete_sequence=[TEAL], title="Filter impact ledger"))
    st.caption("Positive: the filter helps accuracy. Zero or negative: it does not, though it "
               "may still matter for safety, privacy or cost. Small values can be chance.")

with tabs[2]:
    counts = scored.reasons.str.split("|").explode()
    counts = counts[counts != ""].value_counts().rename_axis("reason").reset_index(name="rows")
    st.plotly_chart(px.bar(counts, x="rows", y="reason", orientation="h",
                           color_discrete_sequence=[TEAL], title="Why rows were flagged"))
    st.subheader("Measured against the planted answer key")
    st.dataframe(evaluation, hide_index=True)
    st.plotly_chart(px.histogram(scored, x="score", color_discrete_sequence=[TEAL],
                                 title="Quality scores"))
    st.plotly_chart(px.histogram(scored.assign(words=scored.text.str.split().str.len()),
                                 x="words", color_discrete_sequence=[TEAL],
                                 title="Sentence length (words)"))
    st.dataframe(read_csv(RESULTS / "dedupe_tuning.csv"), hide_index=True)
    st.caption("Duplicate threshold chosen on the tuning set.")

with tabs[3]:
    verdicts = st.multiselect("Verdict", ["drop", "review", "keep"], ["drop", "review"])
    reason = st.selectbox("Reason", ["(any)"] + sorted(counts.reason))
    search = st.text_input("Search text")
    view = scored[scored.verdict.isin(verdicts)]
    if reason != "(any)":
        view = view[view.reasons.str.split("|").map(lambda r: reason in r)]
    if search:
        view = view[view.text.str.contains(search, case=False, regex=False)]
    st.write(f"{len(view):,} records")
    st.dataframe(view[["id", "text", "label", "score", "verdict", "reasons"]].head(500),
                 hide_index=True)
    if len(view):
        row = view[view.id == st.selectbox("Record X-ray", view.id.head(500))].iloc[0]
        left, right = st.columns(2)
        left.markdown("**This record**")
        left.json(row.to_dict())
        if row.duplicate_of:
            right.markdown("**The row it duplicates**")
            right.json(scored[scored.id == row.duplicate_of].iloc[0].to_dict())

with tabs[4]:
    dots = scored.merge(points, on="id")
    st.plotly_chart(px.scatter(dots, x="x", y="y", color="verdict", hover_data=["text", "label"],
                               color_discrete_map={"keep": TEAL, "review": AMBER,
                                                   "drop": "#B91C1C"}, height=650))
    st.caption("Each dot is one sentence. Nearby dots have similar meaning (approximately).")

with tabs[5]:
    st.info("Lite checks only: personal data, quality rules and duplicates. Language, "
            "toxicity, relevance and label checks need large models and run offline. "
            "Do not paste real personal data.")
    kept = scored[scored.verdict == "keep"]

    def lite(text):
        safe, found = redact(text)
        reasons = check_rules(safe, config())
        mine = shingles(normalise(safe))
        score, match = max((jaccard(mine, shingles(normalise(t))), t) for t in kept.text)
        if score >= 0.7:
            reasons.append("NEAR_DUPLICATE")
        return {"safe text": safe, "personal data": ", ".join(found),
                "flags": ", ".join(reasons), "closest kept row": match,
                "similarity": round(score, 2)}

    typed = st.text_input("Type a sentence", "my email is test@example.com where is my card")
    if typed.strip():
        st.json(lite(typed))
    upload = st.file_uploader("Or upload a CSV with a 'text' column (first 200 rows)", "csv")
    if upload:
        try:
            frame = pd.read_csv(upload, keep_default_na=False)
        except Exception:
            frame = pd.DataFrame()
        if "text" not in frame.columns:
            st.error("I could not find a column called 'text' in that file.")
        else:
            st.dataframe(pd.DataFrame([lite(str(t)) for t in frame.text.head(200)]))

with tabs[6]:
    folder = ROOT / "exports" / "v1.0.0"
    for name in ["curated.jsonl", "rejected.jsonl", "manifest.json"]:
        st.download_button(f"Download {name}", (folder / name).read_bytes(), name)
    html = ("<meta charset='utf-8'><h1>DataForge-AI report card</h1>"
            + pd.DataFrame(card).to_html())
    st.download_button("Download report card (HTML)", html, "report_card.html")
    st.json(json.loads((folder / "manifest.json").read_text()))
