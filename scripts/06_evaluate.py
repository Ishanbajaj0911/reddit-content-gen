"""Compare models on held-out prompts: stock model vs fine-tuned.

Automatic metrics:
  - subreddit identifiability: a TF-IDF + logistic-regression classifier trained on REAL comments
    predicts the subreddit of each generated comment; higher accuracy = better style match.
  - length error: |generated words - real median words of that subreddit|.
  - distinct-2: lexical diversity of generations (guards against mode collapse).
Then prints samples for human judgement.

Usage: uv run python scripts/06_evaluate.py data/reddit.parquet --models qwen3.5:4b reddit-writer --n 10
"""
import argparse, collections, pandas as pd, ollama
import sys as _sys; _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--n", type=int, default=10, help="prompts per subreddit")
ap.add_argument("--subs", nargs="*", default=None)
ap.add_argument("--self-test", action="store_true",
                help="only train the subreddit classifier and report its accuracy on held-out REAL comments (ceiling for subreddit_acc)")
args = ap.parse_args()

df = pd.read_parquet(args.src, columns=["subreddit", "body", "score"])
df["subreddit"] = df["subreddit"].astype(str); df["body"] = df["body"].fillna("")
subs = args.subs or sorted(df["subreddit"].unique())
real = df[df["body"].str.split().str.len().between(8, 200)].groupby("subreddit").sample(n=2000, random_state=0)
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True),
                    LogisticRegression(max_iter=2000, C=3))
if args.self_test:
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(real, test_size=0.2, random_state=0, stratify=real["subreddit"])
    clf.fit(tr["body"], tr["subreddit"])
    acc = float((clf.predict(te["body"]) == te["subreddit"]).mean())
    print("classifier accuracy on held-out REAL comments (%d classes): %.3f  (chance = %.3f)"
          % (real["subreddit"].nunique(), acc, 1 / real["subreddit"].nunique()))
    per = pd.Series(clf.predict(te["body"]) == te["subreddit"].to_numpy(), index=te["subreddit"].to_numpy()).groupby(level=0).mean().sort_values()
    print("hardest to identify:\n" + per.head(5).round(3).to_string())
    print("easiest to identify:\n" + per.tail(5).round(3).to_string())
    raise SystemExit(0)
clf.fit(real["body"], real["subreddit"])
median_len = df.assign(w=df["body"].str.split().str.len()).groupby("subreddit")["w"].median()

def distinct2(texts):
    bigrams = collections.Counter(); total = 0
    for t in texts:
        w = t.split(); bg = list(zip(w, w[1:])); bigrams.update(bg); total += len(bg)
    return len(bigrams) / max(total, 1)

SYSTEM = ("You write Reddit comments. Match the voice, humour, length and conventions of the target "
          "subreddit. Plain text only, no links, no usernames.")
results, samples = {}, {}
for m in args.models:
    gens, labels = [], []
    for s in subs:
        for i in range(args.n):
            r = ollama.chat(model=m, think=False, messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Write a Reddit comment for r/%s." % s}],
                options={"temperature": 0.9, "top_p": 0.9, "num_predict": 200, "seed": i})
            gens.append(r["message"]["content"].strip()); labels.append(s)
    pred = clf.predict(gens)
    acc = float((pred == pd.Series(labels)).mean())
    lens = pd.Series([len(g.split()) for g in gens])
    len_err = float((lens - pd.Series(labels).map(median_len)).abs().mean())
    results[m] = {"subreddit_acc": round(acc, 3), "mean_len_err_words": round(len_err, 1),
                  "distinct2": round(distinct2(gens), 3), "n": len(gens)}
    step = max(1, len(gens) // 5)
    samples[m] = list(zip(labels[::step], gens[::step]))

print(pd.DataFrame(results).T.to_markdown())
for m, ss in samples.items():
    print("\n===== samples from %s =====" % m)
    for s, g in ss[:5]:
        print("\n[r/%s]\n%s" % (s, g[:400]))
