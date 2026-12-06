"""Urdu podcast emotion analyser, Streamlit app (Phase 2, Task 5).

Upload a transcribed episode CSV with at least `start_s` and `transcript`.
Outputs: per-clip emotion table (downloadable), 5-minute emotion-trend graph,
and a per-clip emotion timeline. Runs on a free CPU.
"""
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
PALETTE = {
    "neutral": "#9e9e9e", "anger": "#d62728", "happy": "#2ca02c", "sad": "#1f77b4",
    "fear": "#9467bd", "surprise": "#ff7f0e", "disgust": "#8c564b", "contempt": "#e377c2",
    "sarcastic": "#bcbd22", "excited": "#17becf", "sympathetic": "#aec7e8", "hopeful": "#98df8a",
}


class MLP(nn.Module):  # must match podlib.MLP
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


@st.cache_resource(show_spinner="Loading the text encoder and emotion model (first run only)…")
def load_models():
    cfg = json.load(open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8"))
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tok = AutoTokenizer.from_pretrained(cfg["encoder"])
    enc = AutoModel.from_pretrained(cfg["encoder"]).eval()
    clf = MLP(cfg["d_in"], len(cfg["labels"]), hidden=cfg["hidden"])
    clf.load_state_dict(torch.load(os.path.join(MODEL_DIR, "emotion_mlp.pt"), map_location="cpu"))
    clf.eval()
    return cfg, tok, enc, clf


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
        progress.progress(done / len(texts), text=f"Classifying clips… {done}/{len(texts)}")
    return probs


def validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return f"The CSV is missing required column(s): {', '.join(missing)}. It needs at least `start_s` and `transcript`."
    if len(df) == 0:
        return "The CSV has no rows."
    if pd.to_numeric(df["start_s"], errors="coerce").isna().all():
        return "Column `start_s` must contain numbers (clip start time in seconds)."
    return None


st.set_page_config(page_title="Urdu Podcast Emotions", layout="wide")
st.title("Urdu podcast emotion trends")
st.caption("Text-only emotion model (multilingual MiniLM embeddings → MLP trained with focal loss and a "
           "class-balanced sampler on human labels). 12 emotions, 5-minute trend bins.")

up = st.file_uploader("Upload a transcribed episode (CSV with columns `start_s` and `transcript`)", type=["csv"])
if up is None:
    st.info("Waiting for a CSV. Each row is one clip; other columns (speaker, end_s, …) are kept in the output.")
    st.stop()

try:
    raw = pd.read_csv(up, encoding="utf-8")
except UnicodeDecodeError:
    up.seek(0)
    raw = pd.read_csv(up, encoding="utf-8-sig")
except Exception as e:
    st.error(f"Could not read the file as CSV: {e}")
    st.stop()

err = validate(raw)
if err:
    st.error(err)
    st.stop()

df = raw.copy()
df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
bad = df["start_s"].isna().sum()
if bad:
    st.warning(f"{bad} row(s) had a non-numeric `start_s` and were skipped.")
    df = df.dropna(subset=["start_s"])
df = df.sort_values("start_s").reset_index(drop=True)
df["transcript"] = df["transcript"].fillna("").astype(str)

cfg, tok, enc, clf = load_models()
t0 = time.time()
bar = st.progress(0.0, text="Classifying clips…")
probs = predict(df["transcript"].map(collapse_loops).tolist(), cfg, tok, enc, clf, bar)
labels = cfg["labels"]
df["predicted_emotion"] = [labels[i] for i in probs.argmax(1)]
df["confidence"] = probs.max(1).round(3)
df["minute"] = (df["start_s"] / 60).round(2)
bar.progress(1.0, text=f"Done: {len(df)} clips in {time.time() - t0:.1f} s")

c1, c2, c3 = st.columns(3)
c1.metric("Clips", len(df))
c2.metric("Episode length", f"{df['start_s'].max() / 60:.0f} min")
c3.metric("Non-neutral clips", f"{(df['predicted_emotion'] != 'neutral').mean():.0%}")

st.subheader("Emotion trends (share of clips per 5-minute bin)")
df["bin_start_min"] = (df["start_s"] // (BIN_MIN * 60)).astype(int) * BIN_MIN
share = (df.groupby(["bin_start_min", "predicted_emotion"]).size()
         .groupby(level=0).transform(lambda s: s / s.sum()).rename("share").reset_index())
hide_neutral = st.checkbox("Hide neutral (to see the other emotions more clearly)", value=False)
plot_share = share[share.predicted_emotion != "neutral"] if hide_neutral else share
present = [l for l in labels if l in set(plot_share.predicted_emotion)]
color = alt.Color("predicted_emotion:N", title="emotion",
                  scale=alt.Scale(domain=present, range=[PALETTE[l] for l in present]))
trend = alt.Chart(plot_share).mark_line(point=True).encode(
    x=alt.X("bin_start_min:Q", title="minutes from start (bin start)"),
    y=alt.Y("share:Q", title="share of clips", axis=alt.Axis(format="%")),
    color=color, tooltip=["bin_start_min", "predicted_emotion", alt.Tooltip("share:Q", format=".0%")]
).properties(height=320)
st.altair_chart(trend, use_container_width=True)

st.subheader("Per-clip emotion timeline")
tl = alt.Chart(df).mark_circle(size=70).encode(
    x=alt.X("minute:Q", title="minutes from start"),
    y=alt.Y("predicted_emotion:N", title=None, sort=labels),
    color=alt.Color("predicted_emotion:N", legend=None,
                    scale=alt.Scale(domain=labels, range=[PALETTE[l] for l in labels])),
    opacity=alt.Opacity("confidence:Q", legend=None, scale=alt.Scale(domain=[0.2, 1], range=[0.3, 1])),
    tooltip=["minute", "predicted_emotion", "confidence", alt.Tooltip("transcript:N")],
).properties(height=340)
st.altair_chart(tl, use_container_width=True)

st.subheader("Predictions")
show = [c for c in ["segment_id", "speaker", "start_s", "minute", "predicted_emotion", "confidence", "transcript"] if c in df]
st.dataframe(df[show], use_container_width=True, height=360)
buf = io.StringIO()
df.drop(columns=["bin_start_min"]).to_csv(buf, index=False)
st.download_button("Download predictions as CSV", buf.getvalue().encode("utf-8-sig"),
                   file_name="emotion_predictions.csv", mime="text/csv")
