"""DataForge-AI dashboard. It only READS saved results, so it loads fast."""
import base64
import json
from html import escape

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dataforge.common import RESULTS, ROOT, config, normalise, read_csv
from dataforge.dedupe import jaccard, shingles
from dataforge.pii import redact
from dataforge.rules import check_rules

LOGO = ROOT / "assets" / "favicon.png"
st.set_page_config(page_title="DataForge-AI", layout="wide",
                   page_icon=str(LOGO) if LOGO.exists() else "💠")

INK, SOFT = "#1E1B3A", "#6B6890"
LILAC, MINT, PEACH, SKY, PINK, LEMON = ("#B8AEFF", "#9EE6CF", "#FFC9A9", "#A9DCFF",
                                        "#FFB8D2", "#FFE59A")

REASONS = {"EMPTY": "Empty", "GIBBERISH": "Unreadable", "TOO_SHORT": "Too short",
           "LENGTH_ODD": "Unusual length", "NON_ENGLISH": "Not English",
           "LANG_UNSURE": "Language unclear", "TOXIC": "Abusive",
           "TOXIC_MAYBE": "Possibly abusive", "PII_REDACTED": "Personal data hidden",
           "DUP_EXACT": "Exact copy", "DUP_NEAR": "Near copy",
           "SEMANTIC_DUP": "Same meaning", "OFF_DOMAIN": "Off topic",
           "LABEL_SUSPECT": "Likely wrong label", "LABEL_WEAK": "Label worth a look",
           "LABEL_CONFLICT": "Conflicting labels", "NEAR_DUPLICATE": "Near copy"}

# ---------------------------------------------------------------- style
st.html("""<style>
header[data-testid="stHeader"] {display:none;}
[data-testid="stMain"] {scroll-behavior:smooth;}
.stApp {background:linear-gradient(180deg,#F1EFFF 0%,#F4FBF9 45%,#FFF6F1 100%);}
.block-container {max-width:1250px; padding-top:5.2rem; padding-bottom:3rem;}
.nav {position:fixed; top:0; left:0; right:0; z-index:999; background:#17142E;
  display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;
  padding:.7rem 2rem; box-shadow:0 6px 24px rgba(23,20,46,.25);}
.brand {display:flex; align-items:center; gap:.6rem; color:#fff; font-weight:800;
  font-size:1.15rem;}
.mark {width:34px; height:34px; border-radius:11px; display:flex; align-items:center;
  justify-content:center; color:#17142E; font-weight:900; font-size:.95rem;
  background:linear-gradient(135deg,#B8AEFF,#9EE6CF);}
.nav .links a {color:#D9D6F5 !important; text-decoration:none; font-weight:600;
  font-size:.92rem; padding:.4rem .8rem; border-radius:999px; display:inline-block;}
.nav .links a:hover {background:#B8AEFF; color:#17142E !important;}
.hero {background:radial-gradient(circle at 85% 20%,#4B3F9E 0%,#221D4A 45%,#17142E 100%);
  border-radius:28px; padding:3rem 3rem 2.4rem; color:#fff;}
.logo {font-size:3.6rem; font-weight:900; letter-spacing:-.04em; line-height:1.05;
  background:linear-gradient(90deg,#FFFFFF,#B8AEFF 45%,#9EE6CF);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
.tag {font-size:1.2rem; color:#DAD7F7; margin-top:.5rem;}
.steps {display:flex; gap:.6rem; flex-wrap:wrap; margin-top:1.6rem;}
.steps span {background:rgba(255,255,255,.1); border:1px solid rgba(255,255,255,.18);
  border-radius:999px; padding:.45rem 1rem; font-size:.92rem; font-weight:600;}
h2 {scroll-margin-top:90px; color:#1E1B3A; font-weight:850; letter-spacing:-.02em;
  padding-top:2.2rem !important; padding-bottom:0 !important;}
.lead {color:#6B6890; font-size:1.05rem; margin-bottom:.4rem;}
.note {color:#6B6890; font-size:.92rem;}
.cards {display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:1rem;}
.kpi {border-radius:22px; padding:1.3rem 1.4rem; color:#1E1B3A;
  box-shadow:0 10px 30px rgba(30,27,58,.08);}
.kpi .l {font-size:.95rem; font-weight:700; opacity:.75;}
.kpi .v {font-size:2.7rem; font-weight:900; letter-spacing:-.03em; line-height:1.2;}
.kpi .s {font-size:.92rem; font-weight:600;}
.tbl {width:100%; border-collapse:separate; border-spacing:0; background:#fff;
  border-radius:18px; overflow:hidden; color:#1E1B3A; font-size:1rem;
  box-shadow:0 10px 30px rgba(30,27,58,.07);}
.tbl th {background:#E9E6FF; text-align:left; padding:.8rem 1rem;}
.tbl td {padding:.7rem 1rem; border-top:1px solid #EEECFA;}
.tbl .big {font-weight:800; font-size:1.1rem;}
.badge {display:inline-block; border-radius:999px; padding:.3rem .8rem; margin:0 .35rem .35rem 0;
  font-weight:700; font-size:.88rem; color:#1E1B3A; background:#FFC9A9;}
.badge.ok {background:#9EE6CF;}
.rec {background:#fff; border-radius:18px; padding:1.2rem 1.4rem; color:#1E1B3A;
  box-shadow:0 10px 30px rgba(30,27,58,.07); height:100%;}
.rec .t {font-size:1.15rem; font-weight:700; margin:.5rem 0; overflow-wrap:anywhere;}
.st-key-perf, .st-key-map {background:#17142E; border-radius:26px; padding:1.6rem 1.8rem;
  box-shadow:0 18px 45px rgba(23,20,46,.25);}
.st-key-perf, .st-key-map, .st-key-perf p, .st-key-map p {color:#EDEBFF;}
.dark-title {font-size:1.15rem; font-weight:800; color:#fff;}
.st-key-perf .note, .st-key-map .note {color:#BDB9E3;}
.stDownloadButton button {background:#1E1B3A; color:#fff; border-radius:999px; border:0;
  font-weight:700; padding:.6rem 1.3rem;}
.stDownloadButton button p {color:#fff;}
.foot {margin-top:3rem; background:#17142E; color:#BDB9E3; border-radius:20px;
  padding:1.3rem 1.6rem; font-size:.9rem;}
</style>""")


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    def js(name):
        return json.loads((RESULTS / name).read_text())
    return (read_csv(RESULTS / "scored.csv"), js("benchmark_full.json"),
            js("report_card.json"), read_csv(RESULTS / "evaluation.csv"),
            read_csv(RESULTS / "map.csv"))


scored, bench, card, evaluation, points = load()
runs = bench["runs"]


@st.cache_data
def kept_pieces():
    kept = scored[scored.verdict == "keep"]
    return [(shingles(normalise(t)), t) for t in kept.text]


def section(title, anchor, lead):
    st.header(title, anchor=anchor)
    st.html(f"<div class='lead'>{lead}</div>")


def style(fig, height=380, dark=False):
    text = "#EDEBFF" if dark else INK
    grid = "rgba(150,145,200,.25)"
    fig.update_layout(height=height, margin=dict(l=20, r=30, t=30, b=20),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=14, color=text), showlegend=False)
    for update in (fig.update_xaxes, fig.update_yaxes):
        update(gridcolor=grid, zeroline=False, automargin=True, showticklabels=True,
               tickfont=dict(size=13, color=text), showline=True, linecolor=grid,
               title_font=dict(size=13, color=text), title_standoff=12)
    return fig


def show(fig):
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False})


def table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    st.html(f"<table class='tbl'><tr>{head}</tr>{body}</table>")


def badges(reason_text):
    codes = [c for c in reason_text.split("|") if c]
    if not codes:
        return "<span class='badge ok'>No issues found</span>"
    return "".join(f"<span class='badge'>{REASONS.get(c, c)}</span>" for c in codes)


# ---------------------------------------------------------------- navigation and hero
links = [("Overview", "overview"), ("Performance", "performance"), ("Quality checks", "checks"),
         ("Records", "records"), ("Data map", "data-map"), ("Live check", "live"),
         ("Export", "export")]
def logo_tag(size):
    """The logo as an inline image, so it needs no file hosting."""
    path = ROOT / "assets" / "logo.png"
    if not path.exists():
        return "<div class='mark'>DF</div>"
    data = base64.b64encode(path.read_bytes()).decode()
    return (f"<img src='data:image/png;base64,{data}' alt='DataForge-AI logo' "
            f"style='height:{size}px;width:auto;display:block'>")


st.markdown("<div class='nav'><div class='brand'>" + logo_tag(46) + "DataForge-AI</div>"
            "<div class='links'>"
            + "".join(f"<a href='#{a}' target='_self'>{n}</a>" for n, a in links)
            + "</div></div>", unsafe_allow_html=True)

st.html("<div class='hero'><div class='logo'>DataForge-AI</div>"
        "<div class='tag'>Turn messy training data into a dataset you can trust, "
        "and see the proof.</div><div class='steps'>"
        "<span>① Scan every record</span><span>② Score and explain</span>"
        "<span>③ Curate</span><span>④ Prove the lift</span><span>⑤ Export</span>"
        "</div></div>")

# ---------------------------------------------------------------- overview
section("Overview", "overview", "Your dataset before and after curation, at a glance.")
before, after = card["before"], card["after"]
kpis = [
    (LILAC, "Records kept", f"{after['rows']:,}", f"out of {before['rows']:,} scanned"),
    (MINT, "Model quality (macro-F1)", f"{runs['C_curated']['macro_f1']:.1%}",
     f"{bench['gain'] * 100:+.2f} points over raw data"),
    (SKY, "Less text to train on", f"{1 - after['characters'] / before['characters']:.0%}",
     f"{after['characters']:,} characters remain"),
    (PINK, "Personal data hidden", f"{int(scored.reasons.str.contains('PII_REDACTED').sum()):,}",
     "records redacted")]
st.html("<div class='cards'>" + "".join(
    f"<div class='kpi' style='background:{c}'><div class='l'>{l}</div>"
    f"<div class='v'>{v}</div><div class='s'>{s}</div></div>" for c, l, v, s in kpis) + "</div>")

left, right = st.columns([1.15, 1])
with left:
    stages, remaining = [("Scanned", len(scored))], scored
    for name, codes in [("Quality rules", "EMPTY|GIBBERISH|TOO_SHORT"),
                        ("Language & safety", "NON_ENGLISH|TOXIC"), ("Duplicates", "DUP_"),
                        ("Relevance", "OFF_DOMAIN"), ("Labels", "LABEL_SUSPECT")]:
        remaining = remaining[~remaining.reasons.str.contains(codes)]
        stages.append((name, len(remaining)))
    stages.append(("Curated", int((scored.verdict == "keep").sum())))
    st.subheader("Where records went")
    show(style(go.Figure(go.Funnel(
        y=[s[0] for s in stages], x=[s[1] for s in stages], textinfo="value",
        marker=dict(color=[LILAC, "#C3BBFF", SKY, "#A9E6F0", MINT, LEMON, PEACH]),
        textfont=dict(color=INK, size=15), connector=dict(fillcolor="#E9E6FF"))), 420))
    st.html("<div class='note'>Each step removes one kind of problem. The last step also holds "
            "back records that need a human decision.</div>")
with right:
    st.subheader("Dataset report card")
    rows = []
    for key, name in [("rows", "Records"), ("unique_%", "Not duplicated"),
                      ("clean_%", "Passes quality rules"), ("relevant_%", "On topic"),
                      ("non_toxic_%", "Not abusive"),
                      ("labels_not_suspect_%", "Label not suspect"),
                      ("rows_with_pii", "Records with personal data"),
                      ("smallest_intent", "Smallest category")]:
        unit = "%" if key.endswith("%") else ""
        rows.append([name, f"{before[key]:,}{unit}",
                     f"<span class='big'>{after[key]:,}{unit}</span>"])
    table(["Measure", "Before", "After"], rows)
    st.html("<div class='note'>100% is expected where flagged records were removed. "
            "The independent evidence is in Performance. Watch the smallest category: "
            "curation can thin it out.</div>")

# ---------------------------------------------------------------- performance
section("Performance", "performance",
        "The same model and the same unseen questions. Only the training data changes.")
with st.container(key="perf"):
    order = [("A_base", "Before noise", SKY), ("B_raw", "Raw", PEACH),
             ("D_random", "Random removal", PINK), ("C_curated", "Curated", MINT)]
    values = [runs[k]["macro_f1"] * 100 for k, _, _ in order]
    left, right = st.columns(2)
    with left:
        st.html("<div class='dark-title'>Model quality (macro-F1)</div>")
        fig = style(go.Figure(go.Bar(
            x=[n for _, n, _ in order], y=values, marker_color=[c for _, _, c in order],
            text=[f"<b>{v:.2f}%</b>" for v in values], textposition="outside",
            cliponaxis=False, hovertemplate="%{x}: %{y:.2f}%<extra></extra>")), 400, dark=True)
        fig.update_yaxes(range=[min(values) - 3, max(values) + 1.5], ticksuffix="%")
        show(fig)
        st.html("<div class='note'>The scale starts above zero so small gaps are visible.</div>")
    with right:
        st.html("<div class='dark-title'>What each check contributes</div>")
        names = list(bench["ablation"])
        impact = [(runs["C_curated"]["macro_f1"] - bench["ablation"][n]["macro_f1"]) * 100
                  for n in names]
        fig = style(go.Figure(go.Bar(
            y=[n.capitalize() for n in names], x=impact, orientation="h",
            marker_color=[MINT if v > 0 else PEACH for v in impact],
            text=[f"{v:+.2f}" for v in impact], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:+.2f} points<extra></extra>")), 400, dark=True)
        fig.update_xaxes(range=[min(impact + [0]) - .25, max(impact + [0]) + .25])
        show(fig)
        st.html("<div class='note'>Points of quality lost when a check is switched off. Values "
                "near zero may be chance; those checks still matter for safety and cost.</div>")
    recovery = "n/a" if bench["recovery"] is None else f"{bench['recovery']:.0%}"
    st.write(f"Curated beats raw by **{bench['gain'] * 100:+.2f} points** (95% interval "
             f"{bench['ci_low'] * 100:+.2f} to {bench['ci_high'] * 100:+.2f}), beats random "
             f"removal by **{(runs['C_curated']['macro_f1'] - runs['D_random']['macro_f1']) * 100:+.2f} "
             f"points** and recovers **{recovery}** of the damage caused by noise.")

# ---------------------------------------------------------------- quality checks
section("Quality checks", "checks", "What was flagged, and how accurate the flags are.")
counts = scored.reasons.str.split("|").explode()
counts = counts[counts != ""].value_counts()
left, right = st.columns(2)
with left:
    st.subheader("Issues found")
    fig = style(go.Figure(go.Bar(
        y=[REASONS.get(c, c) for c in counts.index], x=counts.values, orientation="h",
        marker_color=[[LILAC, MINT, PEACH, SKY, PINK, LEMON][i % 6] for i in range(len(counts))],
        text=counts.values, textposition="outside", cliponaxis=False)), 480)
    fig.update_yaxes(autorange="reversed")
    show(fig)
    st.html("<div class='note'>One record can have more than one issue.</div>")
with right:
    st.subheader("Accuracy on known problems")
    names = {"exact_dup": "Exact copies", "near_dup": "Near copies",
             "wrong_label": "Wrong labels", "broken": "Unreadable text",
             "off_topic": "Off topic", "non_english": "Not English", "toxic": "Abusive",
             "pii": "Personal data"}
    rows = []
    for r in evaluation.itertuples():
        precision = str(r.precision)
        precision = "—" if precision in ("", "nan") else f"{float(precision):.0%}"
        rows.append([names.get(r.problem, r.problem), f"{r.caught} / {r.planted}",
                     f"<span class='big'>{float(r.recall):.0%}</span>", precision])
    table(["Problem", "Found", "Recall", "Precision"], rows)
    st.html("<div class='note'>Recall: share of known problems found. Precision: share of flags "
            "that were right. These problems were added on purpose, so real data is harder.</div>")

left, right = st.columns(2)
with left:
    st.subheader("Quality scores")
    show(style(px.histogram(scored, x="score", nbins=20, color_discrete_sequence=[LILAC],
                            labels={"score": "Quality score", "count": "Records"}), 340))
    st.html("<div class='note'>Every record starts at 100 and loses points for each issue.</div>")
with right:
    st.subheader("Sentence length")
    words = scored.assign(words=scored.text.str.split().str.len())
    show(style(px.histogram(words, x="words", nbins=30, color_discrete_sequence=[MINT],
                                 labels={"words": "Words per record", "count": "Records"}), 340))
    st.html("<div class='note'>Number of words per record.</div>")

# ---------------------------------------------------------------- records
section("Records", "records", "Open any record and see exactly why it was kept or removed.")
a, b, c = st.columns([1, 1, 1.4])
verdicts = a.multiselect("Decision", ["keep", "review", "drop"], [],
                         placeholder="All decisions")
options = ["All issues"] + sorted(REASONS.get(x, x) for x in counts.index)
reason = b.selectbox("Issue", options)
search = c.text_input("Search text")
view = scored[scored.verdict.isin(verdicts)] if verdicts else scored   # nothing picked = show all
if reason != "All issues":
    code = next(k for k in counts.index if REASONS.get(k, k) == reason)
    view = view[view.reasons.str.split("|").map(lambda r: code in r)]
if search:
    view = view[view.text.str.contains(search, case=False, regex=False)]
st.caption(f"{len(view):,} records match. The first 500 are listed.")
st.dataframe(view[["id", "text", "label", "score", "verdict", "reasons"]].head(500),
             hide_index=True, width="stretch")


def record(title, row):
    extra = ""
    if row.suggested_label:
        extra = f"<div>Suggested label: <b>{escape(row.suggested_label)}</b></div>"
    return (f"<div class='rec'><div class='note'>{title} · {row.id}</div>"
            f"<div class='t'>“{escape(row.text)}”</div>"
            f"<div>Label: <b>{escape(row.label)}</b></div>{extra}"
            f"<div>Score <b>{row.score}</b> · Decision <b>{row.verdict}</b></div>"
            f"<div class='note'>Abusiveness {float(row.toxicity):.2f} · "
            f"Banking relevance {float(row.relevance):.2f} · "
            f"Language {escape(str(row.language))}</div>"
            f"<div style='margin-top:.6rem'>{badges(row.reasons)}</div></div>")


if len(view):
    chosen = st.selectbox("Inspect a record", view.id.head(500))
    row = next(view[view.id == chosen].itertuples())
    left, right = st.columns(2)
    with left:
        st.html(record("Selected record", row))
    if row.duplicate_of:
        with right:
            st.html(record("It duplicates", next(scored[scored.id == row.duplicate_of].itertuples())))

# ---------------------------------------------------------------- data map
section("Data map", "data-map", "Every record as a dot. Sentences with similar meaning sit close.")
with st.container(key="map"):
    dots = scored.merge(points, on="id")
    dots["Decision"] = dots.verdict.map({"keep": "Keep", "review": "Review", "drop": "Drop"})
    fig = px.scatter(dots, x="x", y="y", color="Decision", hover_name="text",
                     hover_data={"label": True, "x": False, "y": False, "Decision": True},
                     color_discrete_map={"Keep": MINT, "Review": LEMON, "Drop": "#FF8FAB"})
    style(fig, 650, dark=True)
    fig.update_traces(marker=dict(size=5, opacity=.85))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.04, title_text=""))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    show(fig)
    st.html("<div class='note'>Hover to read a sentence, drag to zoom, double-click to reset. "
            "Distances are approximate.</div>")

# ---------------------------------------------------------------- live check
section("Live check", "live", "Try the fast checks on your own text.")


def lite(text):
    safe, found = redact(text)
    reasons = check_rules(safe, config())
    mine = shingles(normalise(safe))
    score, match = max((jaccard(mine, pieces), t) for pieces, t in kept_pieces())
    if score >= 0.7:
        reasons.append("NEAR_DUPLICATE")
    return safe, found, reasons, match, score


typed = st.text_input("Type a sentence", "my email is test@example.com where is my card")
if typed.strip():
    safe, found, reasons, match, score = lite(typed)
    hidden = "<span class='badge'>Personal data hidden</span>" if found else ""
    flags = badges("|".join(reasons)) if reasons else (
        "" if found else "<span class='badge ok'>No issues found</span>")
    st.html(f"<div class='rec'><div class='note'>Safe version</div>"
            f"<div class='t'>{escape(safe)}</div>{hidden}{flags}"
            f"<div class='note'>Closest curated record ({score:.0%} overlap): "
            f"{escape(match)}</div></div>")
upload = st.file_uploader("Or upload a CSV with a 'text' column (first 200 rows are checked)",
                          "csv")
if upload:
    try:
        frame = pd.read_csv(upload, keep_default_na=False)
    except Exception:
        frame = pd.DataFrame()
    if "text" not in frame.columns:
        st.error("I could not find a column called 'text' in that file.")
    else:
        results = []
        for value in frame.text.head(200):
            safe, found, reasons, _, score = lite(str(value))
            results.append({"safe text": safe, "personal data": ", ".join(found),
                            "issues": ", ".join(REASONS.get(r, r) for r in reasons),
                            "closest overlap": round(score, 2)})
        st.dataframe(pd.DataFrame(results), hide_index=True, width="stretch")
st.html("<div class='note'>Live checks cover personal data, basic quality and near copies. "
        "Language, safety, topic and label checks run in the full pipeline. "
        "Please do not enter real personal data.</div>")

# ---------------------------------------------------------------- export
section("Export", "export", "Versioned releases you can trace, compare and reuse.")
versions = json.loads((RESULTS / "versions.json").read_text())
st.subheader("Compare versions")
table(["Version", "Rule", "Records", "Model quality (macro-F1)", "Fingerprint"],
      [[f"<b>{v['version']}</b>", v["policy"], f"{v['rows']:,}",
        f"<span class='big'>{v['macro_f1']:.2%}</span>", f"<code>{v['fingerprint']}</code>"]
       for v in versions])
if len(versions) > 1:
    first, last = versions[0], versions[-1]
    st.html(f"<div class='note'>{last['version']} keeps {last['rows'] - first['rows']:+,} "
            f"records compared with {first['version']}, and model quality changes by "
            f"{(last['macro_f1'] - first['macro_f1']) * 100:+.2f} points. The fingerprint "
            "identifies the exact data file, so a result can always be traced to its version.</div>")
chosen = st.selectbox("Choose a version to download", [v["version"] for v in versions])
folder = ROOT / "exports" / chosen
buttons = st.columns(4)
for column, (label, name) in zip(buttons, [("⬇ Curated data", "curated.jsonl"),
                                           ("⬇ Removed and held", "rejected.jsonl"),
                                           ("⬇ Manifest", "manifest.json")]):
    column.download_button(label, (folder / name).read_bytes(), f"{chosen}_{name}",
                           key=f"{chosen}-{name}")
report_html = ("<meta charset='utf-8'><h1>DataForge-AI report card</h1>"
               + pd.DataFrame(card).to_html())
buttons[3].download_button("⬇ Report card", report_html, "report_card.html")
st.html("<div class='note'>Each manifest records the version, date, rule, settings and a "
        "fingerprint of every data file.</div>")
with st.expander("View manifest"):
    st.json(json.loads((folder / "manifest.json").read_text()))

st.html("<div class='foot'><b style='color:#fff'>About this demo data.</b> BANKING77 by PolyAI "
        "(CC BY 4.0) with synthetic noise added for testing. All personal data shown is fake. "
        "Results come from one dataset and one classifier.</div>")
