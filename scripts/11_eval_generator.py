"""Measure the generation engine (best-of-N with scoring) the way a user experiences it.

For each model and a fixed set of (subreddit, topic) prompts, generate with generator.generate(),
take the best draft, and report:
  topic_keywords   share of best drafts mentioning at least half of the topic's keywords (strict, literal)
  topic_judge      share rated >= 7/10 for topic relevance by the general model (semantic)
  length_in_range  share within the requested word range
  style_match      share a TF-IDF classifier trained on REAL comments assigns to the intended subreddit
  rejected         share of requests where every draft failed the safety filter

Usage: uv run python scripts/11_eval_generator.py --models qwen3.5:4b reddit-writer:latest --n-cand 3
"""
import sys as _sys; _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import argparse, json, time, pathlib
_sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # project root for `generator`
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import generator as G

PROMPTS = [
    ("AskReddit", "the weirdest thing a coworker has ever done"),
    ("AskReddit", "a food you refuse to eat"),
    ("AmItheAsshole", "my roommate keeps eating my food"),
    ("relationship_advice", "my partner forgot our anniversary"),
    ("gaming", "a game that aged badly"),
    ("gaming", "loot boxes in full-price games"),
    ("nba", "the best player this season"),
    ("soccer", "a referee decision that ruined the match"),
    ("movies", "a sequel that was better than the original"),
    ("politics", "a new tax plan"),
    ("worldnews", "a heatwave hitting Europe"),
    ("Showerthoughts", "why we press buttons harder when the remote is dying"),
    ("aww", "a puppy learning to climb stairs"),
    ("teenagers", "exams starting next week"),
    ("wallstreetbets", "buying the dip"),
    ("memes", "monday mornings"),
    ("hockey", "a goalie having a terrible night"),
    ("todayilearned", "octopuses have three hearts"),
    ("unpopularopinion", "pineapple belongs on pizza"),
    ("marvelstudios", "the ending of Endgame"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["qwen3.5:4b", "reddit-writer:latest"])
ap.add_argument("--n-cand", type=int, default=3)
ap.add_argument("--length", default="Short (15-40 words)")
ap.add_argument("--out", default="outputs/eval_generator.md")
args = ap.parse_args()

# style classifier on real comments (same as scripts/06_evaluate.py)
df = G._df()
real = df[df["body"].str.split().str.len().between(8, 200)].groupby("subreddit").sample(n=2000, random_state=0)
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True),
                    LogisticRegression(max_iter=2000, C=3))
clf.fit(real["body"], real["subreddit"])
lo, hi, _ = G.LENGTHS[args.length]

rows, samples = [], {}
for model in args.models:
    use_ex = not model.startswith("reddit-writer")
    stats = dict(topic_kw=0, topic_judge=0, length=0, style=0, rejected=0, n=0, secs=0.0)
    samples[model] = []
    for sub, topic in PROMPTS:
        t = time.time()
        cands = G.generate(model, sub, topic, args.length, use_ex, args.n_cand, 0.9, use_judge=True)
        stats["secs"] += time.time() - t
        ok = [c for c in cands if not c.flags]
        stats["n"] += 1
        if not ok:
            stats["rejected"] += 1; continue
        best = ok[0]
        stats["topic_kw"] += best.keyword_topic >= 0.5
        stats["topic_judge"] += G.judge_topic(best.text, topic) >= 0.7
        stats["length"] += lo <= best.words <= hi
        stats["style"] += clf.predict([best.text])[0] == sub
        samples[model].append((sub, topic, best.text, best.topic, best.words))
    n = stats["n"]
    rows.append({"model": G.MODELS.get(model, model), "topic_keywords": stats["topic_kw"] / n, "topic_judge": stats["topic_judge"] / n,
                 "length_in_range": stats["length"] / n, "style_match": stats["style"] / n, "rejected": stats["rejected"] / n,
                 "sec_per_request": stats["secs"] / n})

tab = pd.DataFrame(rows).set_index("model")
pct = tab.copy()
for c in ["topic_keywords", "topic_judge", "length_in_range", "style_match", "rejected"]:
    pct[c] = (pct[c] * 100).round(0).astype(int).astype(str) + "%"
pct["sec_per_request"] = pct["sec_per_request"].round(1)
md = ["# Generation engine evaluation (best of %d drafts, %s)" % (args.n_cand, args.length), "",
      "%d prompts per model, each a (subreddit, topic) pair a user would type. topic_keywords = literal keyword overlap >= 50%%; "
      "topic_judge = general model rates relevance >= 7/10; style_match = classifier trained on real comments picks the intended subreddit." % len(PROMPTS),
      "", pct.to_markdown(), ""]
for model, ss in samples.items():
    md.append(f"\n## Samples: {G.MODELS.get(model, model)}\n")
    for sub, topic, text, tp, w in ss[:8]:
        md.append(f"- **r/{sub}**, topic \"{topic}\" (topic match {int(tp*100)}%, {w} words): {text.replace(chr(10), ' ')}")
pathlib.Path(args.out).write_text("\n".join(md), encoding="utf-8")
print("\n".join(md[:7]))
print("written to", args.out)
