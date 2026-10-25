"""Reddit-style comment generator UI (Streamlit + Ollama).

Run:  uv run streamlit run app.py
"""
import re
import pandas as pd
import streamlit as st
import ollama

BANNED_WORDS = {"kill yourself", "kys", "retard", "faggot", "nigger"}   # extend or swap for a classifier
SYSTEM = ("You write Reddit comments. Match the voice, humour, length and conventions of the target "
          "subreddit. Plain text only, no links, no usernames.")

@st.cache_data
def subreddits():
    df = pd.read_parquet("data/reddit.parquet", columns=["subreddit"])
    bad = {"pikabu", "market76", "gonewild", "the_donald", "chapotraphouse"}
    return sorted(s for s in df["subreddit"].astype(str).unique() if s.lower() not in bad)

@st.cache_data
def few_shots(sub, k=6):
    df = pd.read_parquet("data/reddit.parquet", columns=["subreddit", "body", "score"])
    d = df[df["subreddit"].astype(str) == sub]
    b = d["body"].fillna("")
    ok = b.str.split().str.len().between(8, 100) & ~b.str.contains("http") & (d["score"] >= 10)
    return d[ok].sample(n=min(k, int(ok.sum())), random_state=0)["body"].tolist()

def installed_models():
    try:
        return [m.model for m in ollama.list().models]
    except Exception:
        return []

def clean(text):
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"(^|\s)/?u/\w+", r"\1", text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    low = text.lower()
    if any(w in low for w in BANNED_WORDS):
        return None
    return text

st.set_page_config(page_title="Reddit comment generator", page_icon="💬")
st.title("Reddit-style comment generator")

models = installed_models()
if not models:
    st.error("No Ollama models found. Run `ollama pull qwen3.5:4b` or import a fine-tuned model first.")
    st.stop()

col1, col2 = st.columns(2)
model = col1.selectbox("Model", models, index=0)
sub = col2.selectbox("Subreddit", subreddits(), index=0)
topic = st.text_input("Topic or idea (optional)", placeholder="e.g. a game that aged badly")
length = st.select_slider("Target length", ["one-liner", "short", "medium", "long"], value="short")
use_shots = st.checkbox("Add real examples from the subreddit to the prompt (few-shot)", value=not model.startswith("reddit-writer"))
n = st.slider("How many", 1, 5, 3)
temp = st.slider("Creativity (temperature)", 0.3, 1.3, 0.9, 0.05)

if st.button("Generate", type="primary"):
    words = {"one-liner": "under 15 words", "short": "15-40 words", "medium": "40-90 words", "long": "90-200 words"}[length]
    system = SYSTEM
    if use_shots:
        system += "\n\nReal examples from r/%s:\n\n" % sub + "\n\n".join("- " + s.strip() for s in few_shots(sub))
    user = "Write a Reddit comment for r/%s" % sub + (" about: %s" % topic if topic else "") + ". Length: %s." % words
    for i in range(n):
        with st.spinner("Generating %d/%d" % (i + 1, n)):
            try:
                r = ollama.chat(model=model, think=False,
                                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                                options={"temperature": temp, "top_p": 0.9, "num_predict": 300, "repeat_penalty": 1.1, "seed": i})
            except Exception as e:
                st.error(str(e)); break
        out = clean(r["message"]["content"])
        if out is None:
            st.warning("Sample %d blocked by the output filter." % (i + 1))
        else:
            st.markdown("**r/%s** · sample %d" % (sub, i + 1))
            st.write(out)
            st.divider()
