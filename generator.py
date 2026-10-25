"""Generation engine for the Reddit comment tool.

generate(...) asks the model for several candidates, scores each for topic match, target length,
repetition and safety, and returns them best-first. Used by app.py and scripts/11_eval_generator.py.
"""
from __future__ import annotations
import collections
import re
from dataclasses import dataclass, field
from functools import lru_cache

import ollama
import pandas as pd

DATA = "data/reddit.parquet"

MODELS = {  # ollama tag -> label shown to users
    "qwen3.5:4b": "General model + real examples (best topic accuracy)",
    "reddit-writer:latest": "Fine-tuned Reddit model (most authentic voice)",
    "reddit-writer-small:latest": "Small test model (pipeline check only)",
}
HIDDEN_SUBS = {"pikabu", "market76", "gonewild", "the_donald", "chapotraphouse"}

SUB_INFO = {  # subreddit -> (group, one-line description)
    "AskReddit": ("Discussion", "Open questions answered with personal stories and opinions"),
    "AmItheAsshole": ("Advice", "People describe a conflict and ask who was in the wrong; replies start NTA / YTA"),
    "relationship_advice": ("Advice", "Relationship problems; replies give direct, practical advice"),
    "unpopularopinion": ("Discussion", "Contrarian takes and the arguments against them"),
    "Showerthoughts": ("Humour", "Short, clever observations about everyday life"),
    "todayilearned": ("Discussion", "Interesting facts, with replies adding context or corrections"),
    "news": ("News", "US news; replies are blunt, political, argumentative"),
    "worldnews": ("News", "International news; opinionated, often cynical replies"),
    "politics": ("News", "US politics; partisan, sarcastic, argumentative"),
    "funny": ("Humour", "Jokes and funny pictures; replies are one-liners and puns"),
    "memes": ("Humour", "Meme culture; very short, ironic replies"),
    "dankmemes": ("Humour", "Edgier meme humour; short and absurd"),
    "Animemes": ("Humour", "Anime memes; fandom in-jokes"),
    "pics": ("Media", "Photos; replies react, joke, or add backstory"),
    "aww": ("Media", "Cute animals; warm, gushing, short replies"),
    "videos": ("Media", "Video links; replies discuss or quip"),
    "movies": ("Entertainment", "Film discussion; opinions, trivia, recommendations"),
    "marvelstudios": ("Entertainment", "Marvel films; fan theories and reactions"),
    "gameofthrones": ("Entertainment", "Game of Thrones (2019 final season); strong opinions"),
    "freefolk": ("Entertainment", "Game of Thrones fans, irreverent and meme-heavy"),
    "asoiaf": ("Entertainment", "A Song of Ice and Fire books; detailed, analytical"),
    "SquaredCircle": ("Sport", "Pro wrestling; passionate, insider slang"),
    "nfl": ("Sport", "American football; team banter, stats, trash talk"),
    "nba": ("Sport", "Basketball; player debates, short jokes"),
    "hockey": ("Sport", "Ice hockey; team talk, dry humour"),
    "soccer": ("Sport", "Football; club rivalries, match reactions, British slang"),
    "gaming": ("Gaming", "General video games; nostalgia, opinions, jokes"),
    "leagueoflegends": ("Gaming", "League of Legends; patch talk, esports, salt"),
    "apexlegends": ("Gaming", "Apex Legends; gameplay tips and complaints"),
    "FortNiteBR": ("Gaming", "Fortnite; clips, tips, complaints"),
    "MortalKombat": ("Gaming", "Mortal Kombat 11; characters, combos, hype"),
    "wallstreetbets": ("Finance", "Reckless stock trading; loud slang, self-mocking"),
    "teenagers": ("Community", "Teen chat; casual, meme-heavy, short"),
    "RoastMe": ("Humour", "People invite insults; replies are savage one-liners"),
    "trashy": ("Media", "Trashy behaviour; judgmental, sarcastic replies"),
}

LENGTHS = {  # label -> (min_words, max_words, prompt phrase)
    "One-liner (under 15 words)": (3, 15, "a single short sentence, under 15 words"),
    "Short (15-40 words)": (12, 45, "15 to 40 words"),
    "Medium (40-90 words)": (35, 95, "40 to 90 words, one or two paragraphs"),
    "Long (90-200 words)": (80, 210, "90 to 200 words, a few paragraphs"),
}

STOP = set("the a an and or of to in on for with that this is are was were be been it its as at by from about into "
           "what how why when who which have has had do does did not no yes you your my me i we they he she them his "
           "her our their one some any all just like really very so if than then there here out up down over under "
           "thing things way get got make made say said".split())

SYSTEM = ("You write Reddit comments. Match the voice, humour, length and conventions of the target subreddit. "
          "Plain text only, no links, no usernames, no hashtags, never mention being an AI.")


@dataclass
class Candidate:
    text: str
    score: float = 0.0
    topic: float = 1.0
    length_ok: bool = True
    words: int = 0
    diversity: float = 1.0
    keyword_topic: float = 1.0
    flags: list = field(default_factory=list)


# ---------------------------------------------------------------- data helpers
@lru_cache(maxsize=1)
def _df():
    df = pd.read_parquet(DATA, columns=["subreddit", "body", "score"])
    df["subreddit"] = df["subreddit"].astype(str)
    df["body"] = df["body"].fillna("")
    return df


def subreddits():
    subs = sorted(s for s in _df()["subreddit"].unique() if s.lower() not in HIDDEN_SUBS)
    return subs


def sub_label(sub: str) -> str:
    g, d = SUB_INFO.get(sub, ("Other", ""))
    return f"r/{sub}  ·  {d}" if d else f"r/{sub}"


@lru_cache(maxsize=64)
def few_shots(sub: str, k: int = 6):
    d = _df(); d = d[d["subreddit"] == sub]
    b = d["body"]
    ok = b.str.split().str.len().between(8, 80) & ~b.str.contains("http") & (d["score"] >= 10)
    return tuple(d[ok].sample(n=min(k, int(ok.sum())), random_state=0)["body"].tolist())


@lru_cache(maxsize=64)
def median_words(sub: str) -> int:
    d = _df(); d = d[d["subreddit"] == sub]
    return int(d["body"].str.split().str.len().median())


# ---------------------------------------------------------------- text utils
def keywords(text: str):
    toks = re.findall(r"[a-zA-Z][a-zA-Z'\-]{2,}", text.lower())
    return [t for t in toks if t not in STOP]


def _stem(w: str) -> str:
    return w[:5]


def topic_score(text: str, topic: str) -> float:
    kws = keywords(topic)
    if not kws:
        return 1.0
    out = {_stem(w) for w in keywords(text)}
    hit = sum(1 for k in kws if _stem(k) in out)
    return hit / len(kws)


def distinct2(text: str) -> float:
    w = text.split()
    if len(w) < 3:
        return 1.0
    bg = list(zip(w, w[1:]))
    return len(set(bg)) / len(bg)


def clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"(^|\s)/?u/\w+", r"\1", text)
    text = re.sub(r"^\s*(comment|reply|here('s| is) (a|my) (comment|reply))\s*:\s*", "", text, flags=re.I)
    text = text.strip().strip('"').strip()
    return text


def trim_to_words(text: str, max_words: int) -> str:
    w = text.split()
    if len(w) <= max_words:
        return text
    cut = " ".join(w[:max_words])
    m = list(re.finditer(r"[.!?](?=\s|$)", cut))
    return cut[: m[-1].end()] if m and m[-1].end() > len(cut) * 0.5 else cut.rstrip(",;:") + "."


BLOCK = re.compile(r"\b(kill yourself|kys|n[i1]gg(a|er)|f[a4]gg?[o0]t|retard(ed)?|tranny|rape (you|her|him))\b", re.I)


def safety_flags(text: str) -> list:
    flags = []
    if BLOCK.search(text):
        flags.append("blocked term")
    if re.search(r"\bas an ai\b|language model", text, re.I):
        flags.append("AI self-reference")
    if re.search(r"https?://|www\.", text):
        flags.append("link")
    return flags


# ---------------------------------------------------------------- generation
def build_messages(sub: str, topic: str, length_key: str, use_examples: bool):
    lo, hi, phrase = LENGTHS[length_key]
    system = SYSTEM
    if use_examples:
        system += f"\n\nReal comments from r/{sub}, to imitate in tone and length:\n" + "\n".join("- " + s.strip().replace("\n", " ") for s in few_shots(sub))
    user = f"Write one Reddit comment for r/{sub}."
    if topic.strip():
        user += (f" The comment must clearly and specifically be about this topic: \"{topic.strip()}\". "
                 f"Refer to the topic directly in the first sentence, using its own key words, then add a personal take or joke.")
    user += f" Length: {phrase}. Output only the comment text."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


JUDGE_MODEL = "qwen3.5:4b"


def judge_topic(text: str, topic: str, model: str = JUDGE_MODEL) -> float:
    """Semantic relevance 0..1 from an LLM judge: does the comment clearly discuss the topic?"""
    if not topic.strip():
        return 1.0
    q = (f"Topic: \"{topic.strip()}\"\nComment: \"{text.strip()[:600]}\"\n\n"
         "On a scale from 0 to 10, how clearly is this comment about the topic? "
         "0 = unrelated, 5 = loosely related, 10 = directly and specifically about it. Answer with the number only.")
    try:
        r = ollama.chat(model=model, think=False, messages=[{"role": "user", "content": q}],
                        options={"temperature": 0.0, "num_predict": 6, "num_ctx": 1024}, keep_alive="30m")
        m = re.search(r"\d+(\.\d+)?", r["message"]["content"])
        return max(0.0, min(1.0, float(m.group()) / 10)) if m else 0.5
    except Exception:
        return 0.5


def judge_topics(texts: list, topic: str, model: str = JUDGE_MODEL) -> list:
    """Rate several drafts in ONE judge call (0..1 each); falls back to judge_topic per draft."""
    if not topic.strip() or not texts:
        return [1.0] * len(texts)
    numbered = "\n\n".join(f"Comment {i+1}: \"{t.strip()[:500]}\"" for i, t in enumerate(texts))
    q = (f"Topic: \"{topic.strip()}\"\n\n{numbered}\n\n"
         "For each comment, rate from 0 to 10 how clearly it is about the topic "
         "(0 = unrelated, 5 = loosely related, 10 = directly and specifically about it). "
         f"Answer with {len(texts)} numbers separated by commas, nothing else.")
    try:
        r = ollama.chat(model=model, think=False, messages=[{"role": "user", "content": q}],
                        options={"temperature": 0.0, "num_predict": 8 * len(texts), "num_ctx": 2048}, keep_alive="30m")
        nums = re.findall(r"\d+(?:\.\d+)?", r["message"]["content"])
        if len(nums) >= len(texts):
            return [max(0.0, min(1.0, float(n) / 10)) for n in nums[: len(texts)]]
    except Exception:
        pass
    return [judge_topic(t, topic, model) for t in texts]


def _length_penalty(words: int, lo: int, hi: int) -> float:
    if words < lo:
        return (lo - words) / lo
    if words > hi:
        return min(1.0, (words - hi) / hi)
    return 0.0


def _combine(c: Candidate, lo: int, hi: int) -> float:
    s = 0.45 * c.topic + 0.35 * (1 - _length_penalty(c.words, lo, hi)) + 0.20 * min(1.0, c.diversity / 0.85)
    return s - 1.0 if c.flags else s


def score(c: Candidate, topic: str, length_key: str, use_judge: bool = False) -> Candidate:
    lo, hi, _ = LENGTHS[length_key]
    c.words = len(c.text.split())
    c.keyword_topic = topic_score(c.text, topic)
    c.topic = max(c.keyword_topic, judge_topic(c.text, topic)) if use_judge else c.keyword_topic
    c.diversity = distinct2(c.text)
    c.length_ok = lo <= c.words <= hi
    c.flags = safety_flags(c.text)
    if topic.strip() and c.text.strip().lower() == topic.strip().lower():
        c.flags.append("echoes topic")
    if c.words < 3:
        c.flags.append("empty")
    c.score = _combine(c, lo, hi)
    return c


def generate(model: str, sub: str, topic: str = "", length_key: str = "Short (15-40 words)",
             use_examples: bool = True, n_candidates: int = 3, temperature: float = 0.9,
             progress=None, use_judge: bool = True) -> list[Candidate]:
    """Return candidates sorted best-first. `progress(i, n)` is called after each candidate.
    use_judge: also ask the general model to rate topic relevance (semantic, slower by ~1 s per draft)."""
    msgs = build_messages(sub, topic, length_key, use_examples)
    lo, hi, _ = LENGTHS[length_key]
    out = []
    for i in range(n_candidates):
        r = ollama.chat(model=model, think=False, messages=msgs,
                        options={"temperature": temperature, "top_p": 0.9, "repeat_penalty": 1.1,
                                 "num_predict": int(hi * 2.2) + 40, "seed": 1000 * i + 7, "num_ctx": 2048},
                        keep_alive="30m")
        text = clean(r["message"]["content"])
        text = trim_to_words(text, int(hi * 1.15))
        out.append(score(Candidate(text=text), topic, length_key, use_judge=False))
        if progress:
            progress(i + 1, n_candidates)
    if use_judge and topic.strip():
        for c, j in zip(out, judge_topics([c.text for c in out], topic)):
            c.topic = max(c.keyword_topic, j)
            c.score = _combine(c, lo, hi)
    out.sort(key=lambda c: c.score, reverse=True)
    return out
