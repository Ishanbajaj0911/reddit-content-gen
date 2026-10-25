"""Exploratory analysis of the 1M Reddit comments dataset.

Writes outputs/profile.md (tables) and outputs/*.png (charts).
Usage: uv run python scripts/01_profile.py data/reddit.parquet
"""
import sys, re, pathlib, textwrap
import sys as _sys; _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/reddit.parquet")
out = pathlib.Path("outputs"); out.mkdir(exist_ok=True)
df = pd.read_parquet(src)
df["body"] = df["body"].fillna("")

# ---- basic shape -----------------------------------------------------------
lines = []
P = lines.append
P("# Dataset profile\n")
P(f"- rows: {len(df):,}")
P(f"- columns: {list(df.columns)}")
P(f"- nulls: {df.isna().sum().to_dict()}")
P(f"- duplicate bodies: {df['body'].duplicated().sum():,}")
P(f"- subreddits: {df['subreddit'].nunique()}")

# ---- length stats ----------------------------------------------------------
df["n_chars"] = df["body"].str.len()
df["n_words"] = df["body"].str.split().str.len()
q = df["n_words"].quantile([.05, .25, .5, .75, .9, .95, .99]).round(0)
P("\n## Comment length (words)\n")
P(q.to_frame("words").T.to_markdown())
P(f"\n- mean words: {df['n_words'].mean():.1f}, mean chars: {df['n_chars'].mean():.1f}")
P(f"- share under 10 words: {(df['n_words'] < 10).mean():.1%}")
P(f"- share over 100 words: {(df['n_words'] > 100).mean():.1%}")

# ---- noise markers ---------------------------------------------------------
url = df["body"].str.contains(r"https?://", regex=True)
mention = df["body"].str.contains(r"(?:^|\s)/?u/\w+", regex=True)
sub_ref = df["body"].str.contains(r"(?:^|\s)/?r/\w+", regex=True)
quote = df["body"].str.contains(r"^\s*(?:>|gt;)", regex=True)
markdown = df["body"].str.contains(r"\*\*|__|\[.+?\]\(.+?\)", regex=True)
nonascii = df["body"].str.contains(r"[^\x00-\x7F]", regex=True)
bot_like = df["body"].str.contains(r"I am a bot|^\^|beep boop|this action was performed automatically", case=False, regex=True)
P("\n## Noise markers (share of comments)\n")
P(pd.Series({"has_url": url.mean(), "mentions_user": mention.mean(), "mentions_subreddit": sub_ref.mean(),
             "starts_with_quote": quote.mean(), "markdown_formatting": markdown.mean(),
             "non_ascii": nonascii.mean(), "bot_like": bot_like.mean()}).round(4).to_frame("share").to_markdown())

# ---- score / controversiality ----------------------------------------------
P("\n## Score\n")
P(df["score"].describe(percentiles=[.01, .1, .5, .9, .99]).round(1).to_frame().T.to_markdown())
P(f"\n- share with score <= 0: {(df['score'] <= 0).mean():.1%}")
P(f"- share with score >= 10: {(df['score'] >= 10).mean():.1%}")
P(f"- share with score >= 50: {(df['score'] >= 50).mean():.1%}")
P(f"- controversial share: {df['controversiality'].mean():.2%}")

# ---- per subreddit ---------------------------------------------------------
g = df.groupby("subreddit", observed=True).agg(
    n=("body", "size"), median_words=("n_words", "median"), mean_score=("score", "mean"),
    p90_score=("score", lambda s: s.quantile(.9)), controversial=("controversiality", "mean"),
    url_share=("body", lambda s: s.str.contains("http").mean()))
g = g.sort_values("mean_score", ascending=False).round(2)
P("\n## Per-subreddit summary\n")
P(g.to_markdown())

# ---- samples of high-score comments per subreddit ---------------------------
P("\n## Top-scored sample per subreddit (first 200 chars)\n")
top = df.sort_values("score", ascending=False).groupby("subreddit", observed=True).head(1)
for _, r in top.iterrows():
    body = re.sub(r"\s+", " ", r["body"])[:200]
    P(f"- **r/{r['subreddit']}** (score {int(r['score'])}): {body}")

# ---- SFT candidate pool size -------------------------------------------------
clean = df[(df.n_words.between(8, 300)) & (~url) & (~bot_like) & (~quote) & (df.score >= 5)]
P("\n## Fine-tuning candidate pool\n")
P(f"- comments with 8-300 words, no URL, not bot/quote, score >= 5: {len(clean):,}")
P(clean.groupby("subreddit", observed=True).size().describe().round(0).to_frame("per_subreddit").T.to_markdown())

(out / "profile.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

# ---- charts ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
df["n_words"].clip(upper=200).hist(bins=60, ax=ax, color="#4C72B0")
ax.set_title("Comment length (words, clipped at 200)"); ax.set_xlabel("words"); ax.set_ylabel("comments")
fig.tight_layout(); fig.savefig(out / "length_hist.png", dpi=120)

fig, ax = plt.subplots(figsize=(8, 9))
g["mean_score"].sort_values().plot.barh(ax=ax, color="#4C72B0")
ax.set_title("Mean score by subreddit"); fig.tight_layout(); fig.savefig(out / "score_by_subreddit.png", dpi=120)

fig, ax = plt.subplots(figsize=(8, 9))
g["median_words"].sort_values().plot.barh(ax=ax, color="#55A868")
ax.set_title("Median comment length by subreddit"); fig.tight_layout(); fig.savefig(out / "length_by_subreddit.png", dpi=120)
print("charts written to outputs/")
