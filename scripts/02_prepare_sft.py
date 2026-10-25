"""Build a supervised fine-tuning (SFT) dataset from the Reddit comments.

Each row becomes a chat example:
  system: style card
  user:   "Write a Reddit comment for r/<sub>" (+ optional idea hint = first sentence)
  assistant: the real comment

Filters: 8-300 words, score >= MIN_SCORE, no URLs, no bot text, no quotes, excluded subs,
mostly-ascii. Balanced per subreddit so no community dominates.

Usage: uv run python scripts/02_prepare_sft.py data/reddit.parquet data/sft --per-sub 1500 --min-score 5
"""
import argparse, json, pathlib, random, re
import sys as _sys; _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out_dir")
ap.add_argument("--per-sub", type=int, default=1500)
ap.add_argument("--min-score", type=int, default=5)
ap.add_argument("--exclude", default="gonewild,Pikabu,Market76", help="comma list of subreddits to drop")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
random.seed(args.seed)

df = pd.read_parquet(args.src)
df["body"] = df["body"].fillna("").astype(str)
drop = {s.strip().lower() for s in args.exclude.split(",") if s.strip()}
df = df[~df["subreddit"].astype(str).str.lower().isin(drop)]

b = df["body"]
n_words = b.str.split().str.len()
mask = (
    n_words.between(8, 300)
    & (df["score"] >= args.min_score)
    & ~b.str.contains(r"https?://|www\.", regex=True)
    & ~b.str.contains(r"I am a bot|beep boop|performed automatically|^\^", case=False, regex=True)
    & ~b.str.contains(r"^\s*(?:>|gt;)", regex=True)
    & ~b.str.contains(r"\[removed\]|\[deleted\]", regex=True)
    & (b.str.count(r"[^\x00-\x7F]") < 5)
)
pool = df[mask].copy()
pool["body"] = pool["body"].str.replace(r"\s*\n\s*\n\s*", "\n\n", regex=True).str.strip()
pool = pool.drop_duplicates("body")

parts = []
for sub, grp in pool.groupby("subreddit", observed=True):
    k = min(args.per_sub, len(grp))
    # weighted sampling without replacement (Efraimidis-Spirakis): mild preference for higher score
    w = (grp["score"].clip(lower=1).astype(float)) ** 0.5
    rng = np.random.default_rng(args.seed)
    key = rng.random(len(grp)) ** (1.0 / w.to_numpy())
    parts.append(grp.iloc[np.argsort(-key)[:k]])
sel = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)

SYSTEM = ("You write Reddit comments. Match the voice, humour, length and conventions of the target "
          "subreddit. Plain text only, no links, no usernames.")

def first_sentence(t):
    s = re.split(r"(?<=[.!?])\s+", t.strip(), maxsplit=1)[0]
    return s[:120]

def to_example(r):
    sub = str(r["subreddit"])
    body = r["body"]; hint = first_sentence(body)
    # only give an idea hint when the comment clearly continues past it (>= 2 sentences and the hint
    # is under 60% of the text); otherwise the model learns to echo the hint and stop
    hint_ok = len(re.split(r"(?<=[.!?])\s+", body.strip())) >= 2 and len(hint) < 0.6 * len(body)
    if random.random() < 0.5 or not hint_ok:
        user = f"Write a Reddit comment for r/{sub}."
    else:
        user = f"Write a Reddit comment for r/{sub} that starts from this idea: {hint!r}"
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
        {"role": "assistant", "content": r["body"]},
    ], "subreddit": sub, "score": int(r["score"])}

out = pathlib.Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
n = len(sel); n_val = max(200, int(0.03 * n))
splits = {"val": sel.iloc[:n_val], "train": sel.iloc[n_val:]}
for name, part in splits.items():
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for _, r in part.iterrows():
            f.write(json.dumps(to_example(r), ensure_ascii=False) + "\n")
    print(f"{name}: {len(part):,} examples -> {out / (name + '.jsonl')}")
print("per-subreddit counts (train):")
print(splits["train"]["subreddit"].value_counts().to_string())
