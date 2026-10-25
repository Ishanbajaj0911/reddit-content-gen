"""Reddit-style comment generator UI (Streamlit + Ollama).

Run:  uv run streamlit run app.py
"""
import io, csv, time
import streamlit as st
import ollama
import generator as G

st.set_page_config(page_title="Reddit comment generator", page_icon="💬", layout="wide")
st.title("Reddit-style comment generator")
st.caption("Pick a community, give a topic, and get a comment in that community's voice. "
           "Several drafts are generated and the best one is shown; the others are one click away.")

# ---------------------------------------------------------------- models
try:
    installed = [m.model for m in ollama.list().models]
except Exception:
    installed = []
available = [m for m in G.MODELS if m in installed]
if not available:
    st.error("No Ollama models found. Run `ollama pull qwen3.5:4b` or import a fine-tuned model first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Model", available, format_func=lambda m: G.MODELS[m])
    use_examples = st.checkbox("Show the model real examples from the subreddit", value=not model.startswith("reddit-writer"),
                               help="Puts six real high-scoring comments into the prompt. Recommended for the general model; "
                                    "optional for the fine-tuned one.")
    n_cand = st.slider("Drafts to generate per request", 1, 5, 3, help="More drafts = better pick, slower.")
    use_judge = st.checkbox("Topic accuracy check (judge model rates each draft)", value=True,
                            help="The general model rates how clearly each draft is about your topic. Adds about a second per draft.")
    temp = st.slider("Creativity", 0.3, 1.2, 0.9, 0.05)
    st.divider()
    st.markdown("**How the best draft is chosen**  \nTopic match 45%, target length 35%, non-repetition 20%. "
                "Drafts with links, usernames, blocked terms or AI self-references are rejected.")

# ---------------------------------------------------------------- inputs
subs = G.subreddits()
groups = sorted({G.SUB_INFO.get(s, ("Other", ""))[0] for s in subs})
c1, c2 = st.columns([1, 2])
group = c1.selectbox("Category", ["All"] + groups)
choices = [s for s in subs if group == "All" or G.SUB_INFO.get(s, ("Other", ""))[0] == group]
sub = c2.selectbox("Subreddit", choices, format_func=G.sub_label,
                   index=choices.index("AskReddit") if "AskReddit" in choices else 0)
topic = st.text_input("Topic or idea (optional but recommended)", placeholder="e.g. a game that aged badly, or: my roommate keeps eating my food")
c3, c4 = st.columns([2, 1])
length_key = c3.select_slider("Target length", list(G.LENGTHS), value="Short (15-40 words)")
c4.metric("Typical length on this subreddit", f"{G.median_words(sub)} words")

if "history" not in st.session_state:
    st.session_state.history = []
if "last" not in st.session_state:
    st.session_state.last = None

b1, b2, _ = st.columns([1, 1, 4])
go = b1.button("Generate", type="primary", use_container_width=True)
again = b2.button("Regenerate", use_container_width=True, disabled=st.session_state.last is None)

if go or again:
    bar = st.progress(0, text="Generating drafts…")
    t0 = time.time()
    try:
        cands = G.generate(model, sub, topic, length_key, use_examples, n_cand, temp,
                           progress=lambda i, n: bar.progress(i / n, text=f"Draft {i} of {n}…"), use_judge=use_judge)
    except Exception as e:
        bar.empty(); st.error(f"Generation failed: {e}"); st.stop()
    bar.empty()
    st.session_state.last = {"sub": sub, "topic": topic, "model": model, "cands": cands, "secs": time.time() - t0}
    st.rerun()   # re-render so the Regenerate button and results reflect the new state

last = st.session_state.last
if last and last["cands"]:
    cands = last["cands"]
    best = cands[0]
    ok = [c for c in cands if not c.flags]
    st.subheader(f"Best draft for r/{last['sub']}")
    if not ok:
        st.warning("All drafts were rejected by the safety filter. Try again or change the topic.")
    else:
        best = ok[0]
        st.code(best.text, language=None)   # built-in copy button
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Topic match", f"{int(best.topic * 100)}%")
        m2.metric("Length", f"{best.words} words", "on target" if best.length_ok else "off target")
        m3.metric("Variety", f"{int(best.diversity * 100)}%")
        m4.metric("Time", f"{last['secs']:.1f}s for {len(cands)} drafts")
        if st.button("Save to history"):
            st.session_state.history.append({"subreddit": last["sub"], "topic": last["topic"], "model": G.MODELS[last["model"]],
                                             "comment": best.text, "topic_match": round(best.topic, 2), "words": best.words})
            st.success("Saved.")
    if len(cands) > 1:
        with st.expander(f"Other drafts ({len(cands) - 1})"):
            for c in cands[1:] if ok and cands[0] is best else cands:
                if c is best:
                    continue
                tag = " · ".join(c.flags) if c.flags else f"topic {int(c.topic*100)}% · {c.words} words"
                st.markdown(f"*{tag}*")
                st.code(c.text, language=None)

if st.session_state.history:
    st.divider()
    st.subheader(f"History ({len(st.session_state.history)})")
    st.dataframe(st.session_state.history, use_container_width=True)
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=list(st.session_state.history[0]))
    w.writeheader(); w.writerows(st.session_state.history)
    st.download_button("Download history as CSV", buf.getvalue(), "reddit_comments.csv", "text/csv")
