"""Baseline WITHOUT fine-tuning: few-shot prompting of a stock Ollama model.

Pulls K real high-score comments from the target subreddit as style examples and asks the
model to write a new one. This is the comparison point for the fine-tuned model.

Usage:
  uv run python scripts/03_baseline_ollama.py data/reddit.parquet --sub gaming --topic "a game that aged badly"
  uv run python scripts/03_baseline_ollama.py data/reddit.parquet --model gemma3:4b --sub AskReddit
"""
import argparse, pandas as pd, ollama
import sys as _sys; _sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("--sub", required=True)
ap.add_argument("--topic", default="")
ap.add_argument("--model", default="qwen3.5:4b")
ap.add_argument("--shots", type=int, default=6)
ap.add_argument("--n", type=int, default=3)
args = ap.parse_args()

df = pd.read_parquet(args.src, columns=["subreddit", "body", "score"])
sub = df[df["subreddit"].astype(str).str.lower() == args.sub.lower()]
if sub.empty:
    raise SystemExit("unknown subreddit %s; options: %s" % (args.sub, sorted(df["subreddit"].astype(str).unique())))
b = sub["body"].fillna("")
ok = b.str.split().str.len().between(8, 120) & ~b.str.contains("http") & (sub["score"] >= 10)
shots = sub[ok].sample(n=min(args.shots, int(ok.sum())), random_state=1)["body"].tolist()

examples = "\n\n".join("Example %d:\n%s" % (i + 1, s.strip()) for i, s in enumerate(shots))
system = ("You write comments for the subreddit r/%s. Imitate the tone, length, slang and formatting "
          "of the examples. Output only the comment text. Do not explain.\n\n%s" % (args.sub, examples))
user = "Write a new r/%s comment" % args.sub + (" about: %s." % args.topic if args.topic else ".")

for i in range(args.n):
    r = ollama.chat(model=args.model, think=False,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    options={"temperature": 0.9, "top_p": 0.9, "num_predict": 200, "repeat_penalty": 1.1})
    print("\n--- %s / r/%s / sample %d ---\n%s" % (args.model, args.sub, i + 1, r["message"]["content"].strip()))
