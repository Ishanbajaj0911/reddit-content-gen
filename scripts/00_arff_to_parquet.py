"""Convert the OpenML ARFF copy (or the Kaggle CSV) into a Parquet file.

Usage:
  uv run python scripts/00_arff_to_parquet.py <input.arff|input.csv> data/reddit.parquet
"""
import sys, pathlib
import pandas as pd

src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
if src.suffix.lower() == ".csv":
    df = pd.read_csv(src)
else:
    import arff  # liac-arff
    with open(src, encoding="utf-8") as f:
        raw = arff.load(f)
    cols = [a[0] for a in raw["attributes"]]
    df = pd.DataFrame(raw["data"], columns=cols)

df.columns = [c.strip().lower() for c in df.columns]
df["score"] = pd.to_numeric(df["score"], errors="coerce")
df["controversiality"] = pd.to_numeric(df["controversiality"], errors="coerce").astype("Int8")
# Reddit exports HTML-escape bodies (&gt; quotes, &amp;, &lt;); restore the real characters
import html
df["body"] = df["body"].fillna("").astype(str).map(html.unescape).astype("string")
df["subreddit"] = df["subreddit"].astype("category")
dst.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(dst, index=False)
print(f"wrote {dst}: {len(df):,} rows, columns={list(df.columns)}")
