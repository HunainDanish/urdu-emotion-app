"""Urdu podcast emotion trends: Streamlit app for Phase 2, Task 5.

Upload a transcribed episode CSV with at least `start_s` and `transcript`.
The app predicts one of 12 emotions per clip and shows the episode as an emotion
barcode, the mood over 5-minute stretches, a per-emotion heatmap, the strongest
moments and a downloadable table.
"""
import hashlib
import html
import io
import json
import os
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
REQUIRED = ["start_s", "transcript"]
BIN_MIN = 5
FONT = "IBM Plex Sans"

# Four families keep the charts readable; the heatmap still shows all 12 emotions.
FAMILY = {
    "happy": "Positive", "excited": "Positive", "hopeful": "Positive",
    "anger": "Critical", "contempt": "Critical", "disgust": "Critical", "sarcastic": "Critical",
    "sad": "Low", "sympathetic": "Low", "fear": "Low",
    "surprise": "Surprise", "neutral": "Neutral",
}
FAMILY_COLOR = {"Positive": "#E2A013", "Critical": "#C63D2F", "Low": "#2E6FA7", "Surprise": "#7D5BA6",
                "Neutral": "#DCE2EA"}
FAMILY_NOTE = {"Positive": "happy, excited, hopeful", "Critical": "anger, contempt, disgust, sarcastic",
               "Low": "sad, sympathetic, fear", "Surprise": "surprise"}
FAMILIES = ["Positive", "Critical", "Low", "Surprise"]
EMO_ORDER = ["happy", "excited", "hopeful", "anger", "contempt", "disgust", "sarcastic",
             "sad", "sympathetic", "fear", "surprise"]

st.set_page_config(page_title="Urdu podcast emotions", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Noto+Nastaliq+Urdu:wght@500;700&display=swap');
:root { --ink:#17324F; --ink2:#244A70; --text:#1A2433; --muted:#5A6779; --rule:#DDE3EA; --paper:#F4F6F9;
        --gold:#E2A013; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp small, [data-testid="stMarkdownContainer"] {
  font-family: 'IBM Plex Sans', system-ui, sans-serif !important; }
[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"], footer { display: none !important; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1100px; }

.hero { background: var(--ink); color: #fff; border-radius: 18px; padding: 2.1rem 2.4rem 1.9rem; overflow: hidden;
        display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 1rem 2rem; align-items: end; }
.hero h1 { color: #fff !important; font-size: 2.3rem; white-space: nowrap; line-height: 1.1; font-weight: 700; margin: 0; padding: 0;
           letter-spacing: -0.015em; }
.hero p { color: #C9D6E4; font-size: 1.02rem; line-height: 1.55; margin: .7rem 0 0; max-width: 58ch; }
.hero .ur { font-family: 'Noto Nastaliq Urdu', serif !important; direction: rtl; color: var(--gold);
            font-size: clamp(1.7rem, 3vw, 2.4rem); line-height: 2; white-space: nowrap; margin-bottom: -.6rem; padding: 0 .6rem 0 .2rem; }
.hero .bar { grid-column: 1 / -1; display: flex; height: 8px; border-radius: 4px; overflow: hidden; margin-top: .6rem; }
.hero .bar span { flex: 1; }

[data-testid="stFileUploader"] { margin-top: 1.1rem; }
[data-testid="stFileUploaderDropzone"] { background: #fff; border: 1.5px dashed #9DB0C5; border-radius: 14px;
                                         padding: 1rem 1.3rem; }
[data-testid="stFileUploader"] label p { font-weight: 600; color: var(--text); }

.lede { font-size: 1.3rem; line-height: 1.6; color: var(--text); margin: 1.8rem 0 .4rem; max-width: 72ch; }
.lede b { color: var(--ink); }
.chip { display:inline-block; padding: .08rem .6rem; border-radius: 999px; font-size: .9rem; font-weight: 600;
        color: #fff; vertical-align: 2px; }
.sec { margin: 2.2rem 0 .2rem; }
.sec h3 { font-size: 1.15rem; font-weight: 700; margin: 0; padding: 0; color: var(--text); }
.sec p { color: var(--muted); font-size: .93rem; margin: .25rem 0 0; max-width: 75ch; }
.key { display:flex; flex-wrap:wrap; gap: .4rem 1.3rem; margin: .7rem 0 .2rem; font-size: .88rem; color: var(--muted); }
.key i { display:inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: .4rem; vertical-align: -1px; }
.key b { color: var(--text); font-weight: 600; margin-right: .3rem; }

.moment { background: #fff; border: 1px solid var(--rule); border-top: 5px solid var(--c); border-radius: 12px;
          padding: .9rem 1.1rem 1rem; height: 100%; }
.moment .meta { font-size: .84rem; color: var(--muted); display:flex; flex-wrap: wrap; gap: .35rem .6rem;
                align-items: center; }
.moment .ur { font-family: 'Noto Nastaliq Urdu', serif !important; direction: rtl; text-align: right;
              font-size: 1.02rem; line-height: 2.35; color: var(--text); margin-top: .5rem; }
.how { background: #fff; border: 1px solid var(--rule); border-radius: 14px; padding: 1.3rem 1.5rem; margin-top: 1.6rem;
       color: var(--muted); font-size: .95rem; line-height: 1.6; }
.how h3 { color: var(--text); font-size: 1.1rem; margin: 0 0 .4rem; padding: 0; }
.how code { background: var(--paper); color: var(--ink); }
.foot { color: var(--muted); font-size: .85rem; margin-top: 2.4rem; border-top: 1px solid var(--rule); padding-top: .9rem; }
@media (max-width: 1180px) { .hero h1 { white-space: normal; font-size: 2rem; } }
@media (max-width: 760px) {
  .hero { grid-template-columns: 1fr; padding: 1.5rem 1.3rem; }
  .hero .ur { font-size: 2rem; order: -1; }
  .hero h1 { font-size: 1.7rem; white-space: normal; }
  .lede { font-size: 1.12rem; }
}
</style>
""", unsafe_allow_html=True)


class MLP(nn.Module):  # same architecture as in training
    def __init__(self, d_in, n_out, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_out))

    def forward(self, x):
        return self.net(x)


def collapse_loops(text, max_n=5, min_rep=3):
    """Remove Whisper loops (an n-gram repeated 3+ times in a row), as in training."""
    w = str(text).split()
    out, i = [], 0
    while i < len(w):
        for n in range(max_n, 0, -1):
            gram = w[i:i + n]
            if len(gram) < n:
                continue
            reps = 1
            while w[i + reps * n:i + (reps + 1) * n] == gram:
                reps += 1
            if reps >= min_rep:
                out.extend(gram)
                i += reps * n
                break
        else:
            out.append(w[i])
            i += 1
    return " ".join(out)


@st.cache_resource(show_spinner="Loading the text encoder and emotion model (first run only)")
def load_models():
    cfg = json.load(open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8"))
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tok = AutoTokenizer.from_pretrained(cfg["encoder"])
    enc = AutoModel.from_pretrained(cfg["encoder"]).eval()
    clf = MLP(cfg["d_in"], len(cfg["labels"]), hidden=cfg["hidden"])
    clf.load_state_dict(torch.load(os.path.join(MODEL_DIR, "emotion_mlp.pt"), map_location="cpu"))
    clf.eval()
    return cfg, tok, enc, clf


@st.cache_resource
def prediction_store():
    """Results of files already classified, so changing a view option does not re-run the model."""
    return {}


@torch.no_grad()
def predict(texts, cfg, tok, enc, clf, progress, batch=16):
    mean = np.array(cfg["mean"], dtype=np.float32)
    scale = np.array(cfg["scale"], dtype=np.float32)
    order = np.argsort([len(t) for t in texts])[::-1]
    probs = np.zeros((len(texts), len(cfg["labels"])), dtype=np.float32)
    for i in range(0, len(texts), batch):
        idx = order[i:i + batch]
        b = tok([texts[j] or " " for j in idx], padding=True, truncation=True, max_length=256, return_tensors="pt")
        h = enc(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        e = ((h * m).sum(1) / m.sum(1).clamp(min=1)).numpy()
        x = torch.tensor((e - mean) / scale, dtype=torch.float32)
        probs[idx] = torch.softmax(clf(x), -1).numpy()
        done = min(i + batch, len(texts))
        progress.progress(done / len(texts), text=f"Classifying clips: {done} of {len(texts)}")
    return probs


def validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return (f"The file is missing the column(s) {', '.join(missing)}. "
                "Add a `start_s` column (clip start in seconds) and a `transcript` column, then upload it again.")
    if len(df) == 0:
        return "The file has no rows. Upload a CSV with one row per clip."
    if pd.to_numeric(df["start_s"], errors="coerce").isna().all():
        return "`start_s` must hold numbers: the start time of each clip in seconds."
    return None


def mmss(sec):
    sec = int(sec)
    return f"{sec // 60}:{sec % 60:02d}"


def chip(label):
    fam = FAMILY[label]
    fg = "#1A2433" if fam in ("Positive", "Neutral") else "#fff"
    return f'<span class="chip" style="background:{FAMILY_COLOR[fam]};color:{fg}">{label}</span>'


def section(title, note):
    st.markdown(f'<div class="sec"><h3>{title}</h3><p>{note}</p></div>', unsafe_allow_html=True)


def family_key(with_neutral=False):
    fams = FAMILIES + (["Neutral"] if with_neutral else [])
    items = "".join(
        f'<span><i style="background:{FAMILY_COLOR[f]}"></i><b>{f}</b>{FAMILY_NOTE.get(f, "no clear emotion")}</span>'
        for f in fams)
    st.markdown(f'<div class="key">{items}</div>', unsafe_allow_html=True)


def styled(chart):
    return (chart.properties(padding={"left": 14, "right": 8, "top": 6, "bottom": 4})
            .configure(font=FONT, background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#5A6779", titleColor="#5A6779", gridColor="#E8ECF1", domainColor="#C9D2DD",
                            tickColor="#C9D2DD", labelFontSize=12, titleFontSize=12, titleFontWeight=500))


# header
stripe = "".join(f'<span style="background:{FAMILY_COLOR[f]}"></span>' for f in FAMILIES)
st.markdown(f"""
<div class="hero">
  <div>
    <h1>Emotion arc of an Urdu podcast</h1>
    <p>Upload one transcribed episode. Every clip is read for emotion, and the whole episode is laid out
    so you can see where the conversation turns hopeful, heated or heavy.</p>
  </div>
  <div class="ur">پوڈکاسٹ کے جذبات</div>
  <div class="bar">{stripe}</div>
</div>
""", unsafe_allow_html=True)

up = st.file_uploader("Episode file (CSV with start_s and transcript)", type=["csv"])

source = up
demo_path = os.environ.get("DEMO_CSV")  # local preview only; not set on the hosted app
if source is None and demo_path and os.path.exists(demo_path):
    source = demo_path

cfg_meta = json.load(open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8"))
if source is None:
    st.markdown(f"""
<div class="how">
<h3>What the file needs</h3>
One row per clip, saved as CSV (UTF-8), with two columns:
<code>start_s</code>, when the clip starts in seconds, and <code>transcript</code>, the Urdu text of the clip.
Other columns such as <code>speaker</code> or <code>end_s</code> are kept and come back in the download.
<br><br>
<b>How it reads emotion.</b> Each transcript is embedded with multilingual MiniLM and sorted into 12 emotions by a
small neural network trained on human labels. On episodes it never saw, it scores macro-F1
{cfg_meta.get('test_macro_f1', 0):.2f} across the 12 classes: trust the overall pattern more than any single clip.
About 15 seconds for 150 clips on a CPU, plus a one-time model load.
</div>""", unsafe_allow_html=True)
    st.stop()

try:
    raw = pd.read_csv(source, encoding="utf-8")
except UnicodeDecodeError:
    if hasattr(source, "seek"):
        source.seek(0)
    raw = pd.read_csv(source, encoding="utf-8-sig")
except Exception as e:
    st.error(f"This file could not be read as a CSV ({e}). Save it as CSV (UTF-8) and upload it again.")
    st.stop()

err = validate(raw)
if err:
    st.error(err)
    st.stop()

df = raw.copy()
df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
bad = int(df["start_s"].isna().sum())
if bad:
    st.warning(f"Skipped {bad} row(s) whose `start_s` is not a number.")
    df = df.dropna(subset=["start_s"])
df = df.sort_values("start_s").reset_index(drop=True)
df["transcript"] = df["transcript"].fillna("").astype(str)

# predict (results are reused when only a view option changes)
cfg, tok, enc, clf = load_models()
labels = cfg["labels"]
texts = df["transcript"].map(collapse_loops).tolist()
key = hashlib.sha1("\x1f".join(texts).encode("utf-8")).hexdigest()
store = prediction_store()
if key in store:
    probs, elapsed = store[key]
else:
    t0 = time.time()
    bar = st.progress(0.0, text="Classifying clips")
    probs = predict(texts, cfg, tok, enc, clf, bar)
    elapsed = time.time() - t0
    bar.empty()
    if len(store) >= 20:
        store.pop(next(iter(store)))
    store[key] = (probs, elapsed)

df["predicted_emotion"] = [labels[i] for i in probs.argmax(1)]
df["family"] = df["predicted_emotion"].map(FAMILY)
df["confidence"] = probs.max(1).round(3)
df["minute"] = df["start_s"] / 60
nxt = df["start_s"].shift(-1)
end = pd.to_numeric(df["end_s"], errors="coerce") if "end_s" in df else nxt
df["end_min"] = end.fillna(nxt).fillna(df["start_s"] + 20) / 60
df["time"] = df["start_s"].map(mmss)
df["preview"] = df["transcript"].str.slice(0, 160)

# lede
emo = df[df.family != "Neutral"]
length_min = max(df["end_min"].max(), 1)
if len(emo):
    top = emo.predicted_emotion.value_counts()
    second = f" and {chip(top.index[1])}" if len(top) > 1 else ""
    lead = f"mostly {chip(top.index[0])}{second}"
else:
    lead = "none of them clearly emotional"
st.markdown(
    f'<p class="lede"><b>{len(df)} clips</b> across <b>{length_min:.0f} minutes</b>. '
    f'<b>{len(emo) / len(df):.0%}</b> of them carry an emotion, {lead}.</p>', unsafe_allow_html=True)

# barcode: the whole episode, one bar per clip
section("The episode at a glance",
        "Each bar is one clip, in order, coloured by the emotion family it was read as. Pale bars are neutral. "
        "Hover a bar for its time and text.")
family_key(with_neutral=True)
code = alt.Chart(df).mark_rect(stroke="#fff", strokeWidth=0.6).encode(
    x=alt.X("minute:Q", title=None, scale=alt.Scale(domain=[0, length_min], nice=False),
            axis=alt.Axis(tickMinStep=5, grid=False, labelExpr="datum.value + ' min'")),
    x2="end_min:Q",
    y=alt.value(0), y2=alt.value(56),
    color=alt.Color("family:N", legend=None,
                    scale=alt.Scale(domain=list(FAMILY_COLOR), range=list(FAMILY_COLOR.values()))),
    tooltip=[alt.Tooltip("time:N", title="Starts at"), alt.Tooltip("predicted_emotion:N", title="Emotion"),
             alt.Tooltip("confidence:Q", title="Confidence", format=".0%"), alt.Tooltip("preview:N", title="Text")],
).properties(height=56)
st.altair_chart(styled(code), width="stretch")

# mood over time by family
df["bin"] = (df["start_s"] // (BIN_MIN * 60)).astype(int) * BIN_MIN
bins = sorted(df["bin"].unique())
fam_share = (pd.crosstab(df["bin"], df["family"], normalize="index")
             .reindex(index=bins, columns=FAMILIES + ["Neutral"], fill_value=0))
long = fam_share.reset_index().melt(id_vars="bin", var_name="family", value_name="share")
long["mid"] = long["bin"] + BIN_MIN / 2
long["stretch"] = long["bin"].map(lambda b: f"{b}–{b + BIN_MIN} min")

section("How the mood moves",
        "Share of clips in each 5-minute stretch that fall in each emotion family. "
        "The rest of each stretch is neutral.")
show_neutral = st.toggle("Show neutral clips too", value=False)
fams = FAMILIES + (["Neutral"] if show_neutral else [])
plot = long[long.family.isin(fams)].copy()
plot["order"] = plot.family.map({f: i for i, f in enumerate(fams)})
mood = alt.Chart(plot).mark_area(interpolate="monotone", opacity=0.95).encode(
    x=alt.X("mid:Q", title="minutes from the start",
            scale=alt.Scale(domain=[float(long.mid.min()), float(long.mid.max())], nice=False),
            axis=alt.Axis(tickMinStep=5)),
    y=alt.Y("share:Q", stack="zero", title=None, axis=alt.Axis(format="%", tickCount=5),
            scale=alt.Scale(domain=[0, 1] if show_neutral else [0, max(0.2, float(
                plot.groupby("bin").share.sum().max()) * 1.1)])),
    color=alt.Color("family:N", legend=None, sort=fams,
                    scale=alt.Scale(domain=fams, range=[FAMILY_COLOR[f] for f in fams])),
    order=alt.Order("order:Q"),
    tooltip=[alt.Tooltip("stretch:N", title="Stretch"), alt.Tooltip("family:N", title="Family"),
             alt.Tooltip("share:Q", title="Share of clips", format=".0%")],
).properties(height=300)
st.altair_chart(styled(mood), width="stretch")

# heatmap with every emotion
section("Every emotion, stretch by stretch",
        "Darker cells mean more of that stretch's clips were read as that emotion.")
emo_share = (pd.crosstab(df["bin"], df["predicted_emotion"], normalize="index")
             .reindex(index=bins, columns=EMO_ORDER, fill_value=0))
hm = emo_share.reset_index().melt(id_vars="bin", var_name="emotion", value_name="share")
hm["family"] = hm.emotion.map(FAMILY)
hm["stretch"] = hm["bin"].map(lambda b: f"{b}–{b + BIN_MIN}")
heat = alt.Chart(hm).mark_rect(cornerRadius=3, stroke="#F4F6F9", strokeWidth=2).encode(
    x=alt.X("stretch:N", title="minutes from the start", sort=[f"{b}–{b + BIN_MIN}" for b in bins],
            axis=alt.Axis(labelAngle=0, grid=False, domain=False, ticks=False)),
    y=alt.Y("emotion:N", title=None, sort=EMO_ORDER, axis=alt.Axis(grid=False, domain=False, ticks=False)),
    color=alt.Color("family:N", legend=None,
                    scale=alt.Scale(domain=list(FAMILY_COLOR), range=list(FAMILY_COLOR.values()))),
    opacity=alt.Opacity("share:Q", legend=None, scale=alt.Scale(domain=[0, max(0.25, float(hm.share.max()))],
                                                                range=[0.04, 1])),
    tooltip=[alt.Tooltip("stretch:N", title="Minutes"), alt.Tooltip("emotion:N", title="Emotion"),
             alt.Tooltip("share:Q", title="Share of clips", format=".0%")],
).properties(height=28 * len(EMO_ORDER))
st.altair_chart(styled(heat), width="stretch")

# strongest moments
section("Strongest moments", "The three emotional clips the model is most sure about.")
best = emo.sort_values("confidence", ascending=False).head(3)
if best.empty:
    st.info("No clip in this episode was read as emotional, so there are no moments to show.")
else:
    cols = st.columns(len(best), gap="medium")
    for col, (_, r) in zip(cols, best.iterrows()):
        speaker = f", {html.escape(str(r['speaker']))}" if "speaker" in r and pd.notna(r.get("speaker")) else ""
        text = html.escape(r["transcript"][:300]) + ("…" if len(r["transcript"]) > 300 else "")
        col.markdown(
            f'<div class="moment" style="--c:{FAMILY_COLOR[r.family]}">'
            f'<div class="meta">{chip(r.predicted_emotion)}<span>{r["time"]}{speaker}, {r.confidence:.0%} sure</span></div>'
            f'<div class="ur">{text}</div></div>', unsafe_allow_html=True)

# table and download
section("All clips", "Every clip with its predicted emotion. Download the table to keep the results.")
show = [c for c in ["time", "speaker", "predicted_emotion", "confidence", "transcript"] if c in df]
with st.expander(f"Show all {len(df)} clips"):
    st.dataframe(
        df[show], width="stretch", height=420, hide_index=True,
        column_config={
            "time": st.column_config.TextColumn("Starts at", width="small"),
            "speaker": st.column_config.TextColumn("Speaker", width="small"),
            "predicted_emotion": st.column_config.TextColumn("Emotion", width="small"),
            "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1,
                                                          format="percent", width="small"),
            "transcript": st.column_config.TextColumn("Transcript", width="large"),
        })
buf = io.StringIO()
df.drop(columns=["bin", "time", "preview", "end_min", "minute"]).to_csv(buf, index=False)
st.download_button("Download predictions (CSV)", buf.getvalue().encode("utf-8-sig"),
                   file_name="emotion_predictions.csv", mime="text/csv", type="primary")

st.markdown(
    f'<div class="foot">Text-only model: multilingual MiniLM embeddings and a neural classifier trained on human '
    f'labels, macro-F1 {cfg_meta.get("test_macro_f1", 0):.2f} on unseen episodes. '
    f'This episode took {elapsed:.0f} s to classify.</div>', unsafe_allow_html=True)
