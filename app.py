"""Urdu podcast emotion trends: Streamlit app for Phase 2, Task 5.

Upload a transcribed episode CSV with at least `start_s` and `transcript`.
The app predicts one of 12 emotions per clip and shows the emotion arc over
5-minute bins, a per-clip timeline, the strongest moments and a downloadable table.
"""
import hashlib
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

# Colours grouped by meaning: warm = positive, red/violet = critical, blue = low, grey = neutral.
PALETTE = {
    "neutral": "#C3CAD3",
    "happy": "#E3A21A", "excited": "#F2C94C", "hopeful": "#8DB255",
    "anger": "#C8402F", "contempt": "#9C3D6B", "disgust": "#6E4A8E", "sarcastic": "#D9735B",
    "sad": "#2F6DA3", "sympathetic": "#6FA3C9", "fear": "#3D4F7A",
    "surprise": "#E07B2E",
}
ORDER = ["happy", "excited", "hopeful", "surprise", "sarcastic", "anger", "contempt", "disgust",
         "fear", "sad", "sympathetic", "neutral"]

st.set_page_config(page_title="Urdu podcast emotions", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');
:root { --ink:#1D3B5C; --text:#1B2430; --muted:#5B6878; --rule:#D9DFE7; --paper:#F5F7FA; --turmeric:#D99A1E; }
html, body, [class*="css"], .stMarkdown, .stText, button, input, label { font-family: 'IBM Plex Sans', sans-serif; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
h1, h2, h3 { font-family: 'IBM Plex Sans', sans-serif; color: var(--text); letter-spacing: -0.01em; }
.masthead { display:flex; align-items:flex-end; justify-content:space-between; gap:1.5rem;
            border-bottom: 2px solid var(--ink); padding-bottom: .9rem; margin-bottom: 1.4rem; }
.masthead h1 { font-size: 2.1rem; font-weight: 700; margin: 0; padding: 0; line-height: 1.15; }
.masthead p { color: var(--muted); margin: .35rem 0 0; max-width: 62ch; font-size: .98rem; }
.urdu-title { font-family: 'Noto Nastaliq Urdu', serif; direction: rtl; font-size: 2.1rem; color: var(--ink);
              line-height: 1.9; white-space: nowrap; }
.summary { font-size: 1.22rem; line-height: 1.55; color: var(--text); max-width: 70ch; margin: .2rem 0 1.2rem; }
.summary b { color: var(--ink); }
.chip { display:inline-block; padding: .05rem .55rem; border-radius: 999px; font-size: .85rem; font-weight: 600;
        color: #fff; vertical-align: middle; }
.moment { border-left: 4px solid var(--c); background: #fff; padding: .8rem 1rem .6rem; margin-bottom: .8rem;
          border-radius: 0 6px 6px 0; }
.moment .meta { font-size: .85rem; color: var(--muted); }
.moment .ur { font-family: 'Noto Nastaliq Urdu', serif; direction: rtl; text-align: right; font-size: 1.05rem;
              line-height: 2.3; color: var(--text); margin-top: .3rem; }
.empty { background:#fff; border: 1px dashed var(--rule); border-radius: 8px; padding: 1.4rem 1.6rem; max-width: 760px; }
.empty h3 { margin-top: 0; }
.empty code { background: var(--paper); }
section[data-testid="stSidebar"] { border-right: 1px solid var(--rule); }
.small { font-size: .86rem; color: var(--muted); line-height: 1.5; }
@media (max-width: 760px) { .masthead { flex-direction: column; align-items: flex-start; } .urdu-title { font-size: 1.6rem; } }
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
    fg = "#1B2430" if label in ("excited", "neutral", "happy") else "#fff"
    return f'<span class="chip" style="background:{PALETTE[label]};color:{fg}">{label}</span>'


# sidebar
cfg_meta = json.load(open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8"))
with st.sidebar:
    st.subheader("Episode file")
    up = st.file_uploader("CSV with `start_s` and `transcript`", type=["csv"], label_visibility="visible")
    show_neutral = st.toggle("Include neutral in the arc", value=False)
    st.divider()
    st.markdown(
        f"""<div class="small">
        <b>How it works.</b> Each clip's Urdu transcript is embedded with multilingual MiniLM and classified
        into 12 emotions by a small neural network trained on human labels (focal loss with a class-balanced
        sampler). On unseen episodes it reaches macro-F1 {cfg_meta.get('test_macro_f1', 0):.2f} across the 12 classes,
        so read single clips with care and trends with more confidence.<br><br>
        Runs on CPU; about 15&nbsp;s for 150 clips after the model has loaded.
        </div>""", unsafe_allow_html=True)

# header
st.markdown("""
<div class="masthead">
  <div>
    <h1>Emotion arc of an Urdu podcast</h1>
    <p>Upload one transcribed episode to see which emotions its speakers express, and how that mix changes
    from the first minute to the last.</p>
  </div>
  <div class="urdu-title">پوڈکاسٹ کے جذبات</div>
</div>
""", unsafe_allow_html=True)

# input
source = up
demo_path = os.environ.get("DEMO_CSV")  # local preview only; not set on the hosted app
if source is None and demo_path and os.path.exists(demo_path):
    source = demo_path

if source is None:
    st.markdown("""
<div class="empty">
<h3>Start with an episode file</h3>
<p>Use the <b>Episode file</b> box on the left. The CSV needs one row per clip with:</p>
<ul>
<li><code>start_s</code>: when the clip starts, in seconds from the beginning of the episode</li>
<li><code>transcript</code>: the Urdu text of the clip</li>
</ul>
<p class="small">Other columns such as <code>speaker</code> or <code>end_s</code> are kept and appear in the downloaded results.</p>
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

# predict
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
df["confidence"] = probs.max(1).round(3)
df["minute"] = (df["start_s"] / 60).round(2)
df["time"] = df["start_s"].map(mmss)

# summary sentence
emo = df[df.predicted_emotion != "neutral"]
share_emo = len(emo) / len(df)
length_min = df["start_s"].max() / 60
if len(emo):
    top = emo.predicted_emotion.value_counts()
    second = f", then {chip(top.index[1])}" if len(top) > 1 else ""
    lead = f"most often {chip(top.index[0])}{second}"
else:
    lead = "none of them clearly emotional"
st.markdown(
    f'<p class="summary"><b>{len(df)} clips</b> over <b>{length_min:.0f} minutes</b>. '
    f'<b>{share_emo:.0%}</b> of the clips carry an emotion, {lead}. '
    f'<span class="small">Classified in {elapsed:.0f}&nbsp;s.</span></p>', unsafe_allow_html=True)

# tabs
tab_arc, tab_time, tab_clips = st.tabs(["Emotion arc", "Clip timeline", "All clips"])

df["bin"] = (df["start_s"] // (BIN_MIN * 60)).astype(int) * BIN_MIN
share = (df.groupby(["bin", "predicted_emotion"]).size()
         .groupby(level=0).transform(lambda s: s / s.sum()).rename("share").reset_index())
full = pd.MultiIndex.from_product([sorted(df["bin"].unique()), labels], names=["bin", "predicted_emotion"])
share = share.set_index(["bin", "predicted_emotion"]).reindex(full, fill_value=0).reset_index()
share["bin_label"] = share["bin"].map(lambda b: f"{b}–{b + BIN_MIN} min")
plot = share if show_neutral else share[share.predicted_emotion != "neutral"]
present = [l for l in ORDER if l in set(plot.loc[plot.share > 0, "predicted_emotion"])]
plot = plot[plot.predicted_emotion.isin(present)]
plot["order"] = plot.predicted_emotion.map({l: i for i, l in enumerate(ORDER)})

axis_cfg = dict(labelFont="IBM Plex Sans", titleFont="IBM Plex Sans", labelColor="#5B6878",
                titleColor="#5B6878", gridColor="#E6EAF0", domainColor="#D9DFE7", tickColor="#D9DFE7")

with tab_arc:
    st.markdown(
        '<p class="small">Share of clips in each 5-minute stretch of the episode, by predicted emotion. '
        + ("Neutral clips are included." if show_neutral else
           "Neutral clips are left out so the emotional ones are visible; switch them on in the sidebar.")
        + "</p>", unsafe_allow_html=True)
    color = alt.Color("predicted_emotion:N", title=None, sort=present,
                      scale=alt.Scale(domain=present, range=[PALETTE[l] for l in present]),
                      legend=alt.Legend(orient="bottom", columns=6, labelFont="IBM Plex Sans", symbolType="square"))
    arc = alt.Chart(plot).mark_area(interpolate="monotone", opacity=0.92, line={"strokeWidth": 0.6, "color": "#fff"}).encode(
        x=alt.X("bin:Q", title="minutes from the start", axis=alt.Axis(tickMinStep=BIN_MIN, **axis_cfg)),
        y=alt.Y("share:Q", stack="zero", title="share of clips", axis=alt.Axis(format="%", **axis_cfg)),
        color=color, order=alt.Order("order:Q"),
        tooltip=[alt.Tooltip("bin_label:N", title="Stretch"), alt.Tooltip("predicted_emotion:N", title="Emotion"),
                 alt.Tooltip("share:Q", title="Share", format=".0%")],
    ).properties(height=360).configure_view(strokeWidth=0)
    st.altair_chart(arc, width="stretch")

    st.markdown("#### Strongest moments")
    st.markdown('<p class="small">The three emotional clips the model is most confident about.</p>',
                unsafe_allow_html=True)
    best = emo.sort_values("confidence", ascending=False).head(3)
    if best.empty:
        st.info("No clip in this episode was predicted as emotional.")
    for _, r in best.iterrows():
        speaker = f", {r['speaker']}" if "speaker" in r and pd.notna(r.get("speaker")) else ""
        text = r["transcript"][:420] + ("…" if len(r["transcript"]) > 420 else "")
        st.markdown(
            f'<div class="moment" style="--c:{PALETTE[r.predicted_emotion]}">'
            f'<div class="meta">{chip(r.predicted_emotion)}&nbsp; at {r["time"]}{speaker}'
            f', confidence {r.confidence:.0%}</div>'
            f'<div class="ur">{text}</div></div>', unsafe_allow_html=True)

with tab_time:
    st.markdown('<p class="small">Each dot is one clip, placed at its start time. Paler dots are less certain '
                'predictions. Hover for the transcript.</p>', unsafe_allow_html=True)
    rows = [l for l in ORDER if l in set(df.predicted_emotion)]
    tl = alt.Chart(df).mark_circle(size=90).encode(
        x=alt.X("minute:Q", title="minutes from the start", axis=alt.Axis(**axis_cfg)),
        y=alt.Y("predicted_emotion:N", title=None, sort=rows, axis=alt.Axis(**axis_cfg)),
        color=alt.Color("predicted_emotion:N", legend=None,
                        scale=alt.Scale(domain=list(PALETTE), range=list(PALETTE.values()))),
        opacity=alt.Opacity("confidence:Q", legend=None, scale=alt.Scale(domain=[0.15, 0.8], range=[0.25, 1])),
        tooltip=[alt.Tooltip("time:N", title="Starts at"), alt.Tooltip("predicted_emotion:N", title="Emotion"),
                 alt.Tooltip("confidence:Q", format=".0%"), alt.Tooltip("transcript:N")],
    ).properties(height=34 * len(rows) + 40).configure_view(strokeWidth=0)
    st.altair_chart(tl, width="stretch")

with tab_clips:
    show = [c for c in ["time", "speaker", "predicted_emotion", "confidence", "transcript"] if c in df]
    st.dataframe(
        df[show], width="stretch", height=420, hide_index=True,
        column_config={
            "time": st.column_config.TextColumn("Starts at", width="small"),
            "speaker": st.column_config.TextColumn("Speaker", width="small"),
            "predicted_emotion": st.column_config.TextColumn("Emotion", width="small"),
            "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="percent", width="small"),
            "transcript": st.column_config.TextColumn("Transcript", width="large"),
        })

buf = io.StringIO()
df.drop(columns=["bin", "time"]).to_csv(buf, index=False)
st.download_button("Download predictions (CSV)", buf.getvalue().encode("utf-8-sig"),
                   file_name="emotion_predictions.csv", mime="text/csv", type="primary")
