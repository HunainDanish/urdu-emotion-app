# Urdu podcast emotion trends

Streamlit app for our Deep Learning course project. Upload a transcribed episode as a CSV with the columns
`start_s` and `transcript`; the app predicts one of 12 emotions per clip and shows a 5-minute trend graph,
a per-clip timeline and a table you can download as CSV.

This repository contains code and trained weights only (no project data, audio or labels).

* `app.py`: the app
* `model/emotion_mlp.pt`, `model/config.json`: MLP classifier (focal loss + class-balanced sampler, trained on
  human labels) and its feature scaler. Text is embedded with
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, downloaded from the Hugging Face Hub on first run.

Run locally:

```
pip install -r requirements.txt
streamlit run app.py
```
